from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch_geometric
from torch_geometric.nn import GATConv, GCNConv, GraphConv, SAGEConv

from config.graph_learning_hpo import STUDY_MANIFEST
from mi.data.feature_bank import (
    GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT,
    GROUPED_EDGE_COMPONENT_STATES_PAYLOAD_FORMAT,
    FeatureBankCaseManifest,
    FeatureBankGraphSpec,
    FeatureBankLayout,
    FeatureBankMetadata,
    FeatureBankPool,
    FeatureBankShard,
    FeatureTensorSpec,
    write_feature_bank_manifest,
)
from mi.data.feature_bank_dataset import FeatureBankSplit
from mi.importance.feature_alignment import (
    FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE,
    FeatureAttentionAlignmentSpec,
)
from mi.importance.learned.backends.directed_graph_adapter import (
    DIRGNN_CONVOLUTION_GAT,
    DIRGNN_CONVOLUTION_GCN,
    DIRGNN_CONVOLUTION_SAGE,
    ComponentGraphDirGNNClassifier,
    DirGNNLineGraphClassifier,
)
from mi.importance.learned.backends.feature_attention_adapter import (
    FeatureAttentionComponentGraphClassifier,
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
    ModularPipelineSelection,
    default_modular_pipeline_selection,
)
from mi.importance.training import graph_learner as line_graph_experiment
from mi.importance.training.graph_learner import (
    CHECKPOINT_POLICY_BEST,
    CHECKPOINT_POLICY_NONE,
    COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD,
    DAGFORMER_OPERATOR_CONTRACT_FIELD,
    DIRGNN_OPERATOR_CONTRACT_FIELD,
    DIRGNN_OPERATOR_CONTRACT_VERSION,
    configure_component_evaluation_context_edge_budget,
    create_line_graph_trainer,
    current_component_edge_pipeline_contract,
    current_dagformer_operator_contract,
    current_dirgnn_operator_contract,
    dagformer_operator_contract_is_compatible,
    line_graph_metrics_artifact_matches,
    load_line_graph_backend_setup_from_checkpoint,
    preflight_support_pool_contracts,
    require_current_dagformer_operator_contract,
    save_line_graph_run,
    select_case_stores,
    validate_store_metadata_compatibility,
)
from mi.importance.training.graph_learner import (
    build_line_graph_backend as _build_line_graph_backend,
)
from mi.importance.training.graph_trainer import (
    LineGraphTrainResult,
    TrainSnapshot,
    ValidationSnapshot,
)

DEMO_FEATURE_VERSION = "demo_raw_feature_bank"

# The saved alignment spec below belongs to the raw feature attention model on the
# directed line graph with alignment_input_dim=12, which gives role_dim=2 for six
# feature roles.
RAW_FEATURE_ATTENTION_SPEC_DICT = {
    "alignment_kind": FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    "input_dim": 12,
    "feature_attention_contract": (FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE),
    "feature_creation": FEATURE_CREATION_RAW,
    "role_dim": 2,
    "role_slot_count": 6,
}


def _train_result():
    return LineGraphTrainResult(
        losses=[1.0],
        train_history=[],
        validation_history=[],
        best_step=1,
        best_metric=0.3,
        final_loss=1.0,
        best_metrics={"auroc": 0.3},
        final_metrics={"auroc": 0.3},
    )


def _dagformer_setup():
    return build_line_graph_backend(
        "dagformer",
        hidden_dim=16,
        num_layers=2,
        num_heads=2,
        dropout=0.1,
        top_k=None,
        alignment_input_dim=_feature_attention_input_dim(FEATURE_CREATION_RAW),
    )


def test_dagformer_operator_contract_accepts_only_the_pinned_graph_transformer() -> (
    None
):
    contract = current_dagformer_operator_contract()
    payload = {DAGFORMER_OPERATOR_CONTRACT_FIELD: contract}

    require_current_dagformer_operator_contract(
        payload,
        backend=GRAPH_LEARNING_DAGFORMER,
    )
    assert dagformer_operator_contract_is_compatible(
        payload,
        backend=GRAPH_LEARNING_DAGFORMER,
    )

    legacy = deepcopy(payload)
    legacy[DAGFORMER_OPERATOR_CONTRACT_FIELD]["attention_backend"] = "factorized"
    with pytest.raises(ValueError, match="do not match the pinned GraphTransformer"):
        require_current_dagformer_operator_contract(
            legacy,
            backend=GRAPH_LEARNING_DAGFORMER,
        )
    assert not dagformer_operator_contract_is_compatible(
        legacy,
        backend=GRAPH_LEARNING_DAGFORMER,
    )


def _feature_attention_slot_count(
    feature_creation: str,
    graph_representation: str = GRAPH_REPRESENTATION_LINE_DIGRAPH,
) -> int:
    if feature_creation == FEATURE_CREATION_RAW:
        return 6
    raise AssertionError(f"Unexpected feature_creation={feature_creation!r}.")


def _feature_attention_input_dim(
    feature_creation: str,
    graph_representation: str = GRAPH_REPRESENTATION_LINE_DIGRAPH,
    *,
    role_dim: int = 2,
) -> int:
    return int(role_dim) * _feature_attention_slot_count(
        feature_creation,
        graph_representation,
    )


def _component_graph_selection(
    graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED,
    *,
    graph_learning: str = GRAPH_LEARNING_DIRGNN,
) -> ModularPipelineSelection:
    return ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_representation=GRAPH_REPRESENTATION_COMPONENT_GRAPH,
        graph_learning=graph_learning,
        graph_connectivity=graph_connectivity,
    )


def build_line_graph_backend(
    backend: str,
    *,
    hidden_dim: int,
    num_layers: int,
    num_heads: int,
    dropout: float,
    top_k: int | None,
    max_context_edges_per_batch: int = 0,
    fully_connected_eval_contexts_per_batch: int = 0,
    feature_alignment: str = FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    alignment_input_dim: int | None = None,
    feature_attention_max_batch_size: int | None = None,
    feature_attention_role_dim: int | None = None,
    feature_attention_num_layers: int | None = None,
    feature_attention_num_heads: int | None = None,
    modular_selection: ModularPipelineSelection | None = None,
    dirgnn_convolution: str = "graphconv",
):
    if modular_selection is None:
        modular_selection = default_modular_pipeline_selection()
    return _build_line_graph_backend(
        backend,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout=dropout,
        max_context_edges_per_batch=max_context_edges_per_batch,
        fully_connected_eval_contexts_per_batch=(
            fully_connected_eval_contexts_per_batch
        ),
        top_k=top_k,
        feature_alignment=feature_alignment,
        alignment_input_dim=alignment_input_dim,
        feature_attention_max_batch_size=feature_attention_max_batch_size,
        feature_attention_role_dim=feature_attention_role_dim,
        feature_attention_num_layers=feature_attention_num_layers,
        feature_attention_num_heads=feature_attention_num_heads,
        modular_selection=modular_selection,
        dirgnn_convolution=dirgnn_convolution,
    )


def _build_backend_for_selection(selection: ModularPipelineSelection):
    return build_line_graph_backend(
        selection.graph_learning,
        hidden_dim=16,
        num_layers=1,
        num_heads=1,
        dropout=0.0,
        top_k=None,
        feature_alignment=selection.feature_alignment,
        alignment_input_dim=_feature_attention_input_dim(
            selection.feature_creation,
            selection.graph_representation,
        ),
        modular_selection=selection,
    )


def test_build_line_graph_backend_requires_explicit_modular_selection():
    with pytest.raises(ValueError, match="explicit modular_selection"):
        _build_line_graph_backend(
            "dagformer",
            hidden_dim=16,
            num_layers=2,
            num_heads=2,
            dropout=0.1,
            top_k=None,
            alignment_input_dim=12,
        )


def test_create_line_graph_trainer_forwards_stopping_and_validation_contract():
    setup = build_line_graph_backend(
        "dagformer",
        hidden_dim=16,
        num_layers=1,
        num_heads=1,
        dropout=0.0,
        top_k=None,
        alignment_input_dim=_feature_attention_input_dim(FEATURE_CREATION_RAW),
    )

    trainer = create_line_graph_trainer(
        setup,
        device="cpu",
        max_steps=1,
        learning_rate=1e-3,
        weight_decay=0.0,
        cases_per_step=1,
        eval_every_steps=1,
        patience_evals=1,
        early_stopping_min_delta=0.25,
        validation_interpbench_example_count=100,
    )

    assert trainer.config.early_stopping_min_delta == 0.25
    assert trainer.config.validation_interpbench_example_count == 100


def test_build_line_graph_backend_carries_graph_agnostic_connectivity_control():
    setup = build_line_graph_backend(
        "dagformer",
        hidden_dim=16,
        num_layers=1,
        num_heads=1,
        dropout=0.0,
        top_k=None,
        alignment_input_dim=_feature_attention_input_dim(FEATURE_CREATION_RAW),
        modular_selection=ModularPipelineSelection(
            feature_creation=FEATURE_CREATION_RAW,
            feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            graph_representation=GRAPH_REPRESENTATION_LINE_DIGRAPH,
            graph_learning=GRAPH_LEARNING_DAGFORMER,
            graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
        ),
    )

    assert setup.modular_selection is not None
    assert setup.modular_selection.graph_connectivity == GRAPH_CONNECTIVITY_NO_EDGES
    assert setup.graph_connectivity == GRAPH_CONNECTIVITY_NO_EDGES
    assert setup.run_label == "dagformer_raw_feature_attention_no_edges"
    assert setup.checkpoint_name == (
        "line_graph_dagformer_raw_feature_attention_no_edges.pt"
    )


def _feature_attention_selection(
    *,
    feature_creation: str = FEATURE_CREATION_RAW,
    graph_representation: str = GRAPH_REPRESENTATION_LINE_DIGRAPH,
    graph_learning: str = GRAPH_LEARNING_DAGFORMER,
    graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED,
) -> ModularPipelineSelection:
    return ModularPipelineSelection(
        feature_creation=feature_creation,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_representation=graph_representation,
        graph_learning=graph_learning,
        graph_connectivity=graph_connectivity,
    )


@pytest.mark.parametrize(
    ("graph_connectivity", "expected_use_bn"),
    [
        pytest.param(GRAPH_CONNECTIVITY_OBSERVED, True, id="observed"),
        pytest.param(GRAPH_CONNECTIVITY_NO_EDGES, True, id="no-edges"),
        pytest.param(GRAPH_CONNECTIVITY_FULLY_CONNECTED, True, id="fully-connected"),
    ],
)
def test_dagformer_backend_enforces_adjacency_only_batchnorm_policy(
    graph_connectivity: str,
    expected_use_bn: bool,
) -> None:
    selection = _feature_attention_selection(
        feature_creation=FEATURE_CREATION_RAW,
        graph_connectivity=graph_connectivity,
    )
    setup = _build_line_graph_backend(
        GRAPH_LEARNING_DAGFORMER,
        hidden_dim=8,
        num_layers=1,
        num_heads=2,
        dropout=0.0,
        use_bn=expected_use_bn,
        top_k=None,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        alignment_input_dim=_feature_attention_input_dim(FEATURE_CREATION_RAW),
        fully_connected_eval_contexts_per_batch=3,
        modular_selection=selection,
    )

    assert setup.modular_selection == selection
    assert setup.graph_connectivity == graph_connectivity
    assert setup.dagformer_operator_contract == current_dagformer_operator_contract()
    assert setup.model.graph_learner.config.use_bn is expected_use_bn
    assert setup.model.graph_learner.config.fully_connected_eval_contexts_per_batch == 3
    assert "factorized" not in setup.run_label

    with pytest.raises(ValueError, match="use_bn contradicts"):
        _build_line_graph_backend(
            GRAPH_LEARNING_DAGFORMER,
            hidden_dim=8,
            num_layers=1,
            num_heads=2,
            dropout=0.0,
            use_bn=not expected_use_bn,
            top_k=None,
            feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            alignment_input_dim=_feature_attention_input_dim(FEATURE_CREATION_RAW),
            fully_connected_eval_contexts_per_batch=3,
            modular_selection=selection,
        )


@pytest.mark.parametrize(
    "graph_connectivity",
    (GRAPH_CONNECTIVITY_OBSERVED, GRAPH_CONNECTIVITY_NO_EDGES),
)
def test_build_line_graph_backend_returns_expected_component_graph_contract(
    graph_connectivity: str,
) -> None:
    selection = _component_graph_selection(graph_connectivity)
    setup = build_line_graph_backend(
        GRAPH_LEARNING_DIRGNN,
        hidden_dim=16,
        num_layers=2,
        num_heads=1,
        dropout=0.1,
        top_k=None,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        alignment_input_dim=_feature_attention_input_dim(
            FEATURE_CREATION_RAW,
            GRAPH_REPRESENTATION_COMPONENT_GRAPH,
        ),
        max_context_edges_per_batch=3,
        modular_selection=selection,
    )

    assert setup.backend == GRAPH_LEARNING_DIRGNN
    assert setup.modular_selection == selection
    assert isinstance(setup.model, FeatureAttentionComponentGraphClassifier)
    assert isinstance(setup.model.graph_learner, ComponentGraphDirGNNClassifier)
    assert isinstance(
        setup.model.graph_learner.layers[0].message_passing.conv_in,
        GraphConv,
    )
    assert setup.feature_alignment_spec == FeatureAttentionAlignmentSpec(
        input_dim=12,
        feature_creation=FEATURE_CREATION_RAW,
        role_dim=2,
        role_slot_count=6,
        component_node_roles=True,
    )
    assert setup.model.graph_input_dim == 6
    assert setup.model.edge_skip_dim == 12
    assert setup.model.graph_learner.component_edge_pipeline.edge_skip_channels == 12
    assert (
        setup.feature_metadata.dynamic_payload_format
        == GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT
    )
    assert (
        current_component_edge_pipeline_contract(selection)["component_edge_readout"]
        == "ordered_component_node_endpoint_readout"
    )
    expected_suffix = (
        "_no_edges" if graph_connectivity == GRAPH_CONNECTIVITY_NO_EDGES else ""
    )
    assert setup.run_label == (
        f"dirgnn_raw_feature_attention_component_graph{expected_suffix}"
    )
    assert setup.checkpoint_name == (
        f"line_graph_dirgnn_raw_feature_attention_component_graph{expected_suffix}.pt"
    )


_DIRGNN_GRAPH_LEARNER_TYPES = {
    GRAPH_REPRESENTATION_LINE_DIGRAPH: (
        FeatureAttentionLineGraphClassifier,
        DirGNNLineGraphClassifier,
    ),
    GRAPH_REPRESENTATION_COMPONENT_GRAPH: (
        FeatureAttentionComponentGraphClassifier,
        ComponentGraphDirGNNClassifier,
    ),
}


def _executable_dirgnn_hpo_entries():
    return list(
        {
            arm.modular_selection: arm
            for arm in STUDY_MANIFEST.arms
            if arm.grid == GRAPH_LEARNING_DIRGNN
        }.values()
    )


def test_build_line_graph_backend_constructs_every_dirgnn_hpo_cell():
    dirgnn_entries = _executable_dirgnn_hpo_entries()

    assert {
        (
            entry.modular_selection.graph_representation,
            entry.modular_selection.graph_connectivity,
        )
        for entry in dirgnn_entries
    } == {
        (graph_representation, graph_connectivity)
        for graph_representation in _DIRGNN_GRAPH_LEARNER_TYPES
        for graph_connectivity in (
            GRAPH_CONNECTIVITY_OBSERVED,
            GRAPH_CONNECTIVITY_NO_EDGES,
        )
    } | {(GRAPH_REPRESENTATION_COMPONENT_GRAPH, GRAPH_CONNECTIVITY_FULLY_CONNECTED)}
    assert len(dirgnn_entries) == 5
    for entry in dirgnn_entries:
        setup = _build_backend_for_selection(entry.modular_selection)
        model_type, graph_learner_type = _DIRGNN_GRAPH_LEARNER_TYPES[
            entry.modular_selection.graph_representation
        ]

        assert setup.backend == GRAPH_LEARNING_DIRGNN
        assert setup.modular_selection == entry.modular_selection
        assert isinstance(setup.model, model_type)
        assert isinstance(setup.model.graph_learner, graph_learner_type)


def test_evaluation_context_budget_preserves_every_dirgnn_configuration():
    for entry in _executable_dirgnn_hpo_entries():
        setup = _build_backend_for_selection(entry.modular_selection)
        graph_learner = setup.model.graph_learner
        config_before = deepcopy(graph_learner.config)
        state_keys_before = tuple(setup.model.state_dict())
        graph_learner.configure_evaluation_context_edge_budget(123)
        assert graph_learner._evaluation_max_context_edges_per_batch == 123
        assert graph_learner.config == config_before
        assert tuple(setup.model.state_dict()) == state_keys_before


@pytest.mark.parametrize("invalid", [True, 0, -1])
def test_component_evaluation_context_budget_rejects_invalid_values(
    invalid: object,
) -> None:
    setup = _build_backend_for_selection(
        next(
            entry.modular_selection
            for entry in _executable_dirgnn_hpo_entries()
            if entry.modular_selection.graph_learning == GRAPH_LEARNING_DIRGNN
        )
    )
    expected_error = TypeError if invalid is True else ValueError
    with pytest.raises(expected_error, match="must be an integer|must be positive"):
        configure_component_evaluation_context_edge_budget(
            setup,
            max_context_edges_per_batch=invalid,
        )


def test_line_evaluation_context_budget_rejects_component_graph_wrappers() -> None:
    setup = _build_backend_for_selection(_component_graph_selection())
    line_setup = _build_backend_for_selection(
        ModularPipelineSelection(
            feature_creation=FEATURE_CREATION_RAW,
            feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            graph_representation=GRAPH_REPRESENTATION_LINE_DIGRAPH,
            graph_learning=GRAPH_LEARNING_DIRGNN,
            graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
        )
    )
    for invalid_setup in (
        setup,
        replace(setup, model=setup.model.graph_learner),
        replace(line_setup, modular_selection=setup.modular_selection),
    ):
        with pytest.raises(
            TypeError, match="applies only to DirGNN on the directed line graph"
        ):
            configure_component_evaluation_context_edge_budget(
                invalid_setup, max_context_edges_per_batch=123
            )
    assert (
        configure_component_evaluation_context_edge_budget(
            line_setup, max_context_edges_per_batch=123
        )
        == 123
    )


def _save_dirgnn_component_checkpoint(
    tmp_path,
    *,
    hidden_dim=8,
    dirgnn_convolution="graphconv",
):
    selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_representation=GRAPH_REPRESENTATION_LINE_DIGRAPH,
        graph_learning=GRAPH_LEARNING_DIRGNN,
        graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
    )
    setup = build_line_graph_backend(
        GRAPH_LEARNING_DIRGNN,
        hidden_dim=hidden_dim,
        num_layers=1,
        num_heads=1,
        dropout=0.0,
        top_k=None,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        alignment_input_dim=_feature_attention_input_dim(FEATURE_CREATION_RAW),
        modular_selection=selection,
        dirgnn_convolution=dirgnn_convolution,
    )
    result = _train_result()

    artifacts = save_line_graph_run(
        tmp_path,
        setup=setup,
        result=result,
        case_ids=["3"],
        trainer_args={
            "resolved_hparams": {
                "hidden_dim": hidden_dim,
                "num_layers": 1,
                "dropout": 0.0,
                "alignment_input_dim": _feature_attention_input_dim(
                    FEATURE_CREATION_RAW
                ),
            }
        },
        checkpoint_policy=CHECKPOINT_POLICY_BEST,
    )
    return setup, selection, artifacts


@pytest.mark.parametrize(
    ("convolution", "branch_type"),
    (
        (DIRGNN_CONVOLUTION_GCN, GCNConv),
        (DIRGNN_CONVOLUTION_SAGE, SAGEConv),
        (DIRGNN_CONVOLUTION_GAT, GATConv),
    ),
)
def test_dirgnn_component_checkpoint_roundtrips_real_operator(
    tmp_path,
    convolution,
    branch_type,
):
    setup, selection, artifacts = _save_dirgnn_component_checkpoint(
        tmp_path,
        dirgnn_convolution=convolution,
    )
    checkpoint_path = tmp_path / setup.checkpoint_name

    checkpoint_payload, loaded_setup = load_line_graph_backend_setup_from_checkpoint(
        checkpoint_path,
        device="cpu",
    )

    assert checkpoint_payload[DIRGNN_OPERATOR_CONTRACT_FIELD] == (
        current_dirgnn_operator_contract(convolution)
    )
    assert (
        artifacts.dirgnn_operator_contract
        == (checkpoint_payload[DIRGNN_OPERATOR_CONTRACT_FIELD])
    )
    assert setup.dirgnn_operator_contract == loaded_setup.dirgnn_operator_contract
    graph_learner = loaded_setup.model.graph_learner
    assert isinstance(graph_learner, DirGNNLineGraphClassifier)
    assert graph_learner.config.convolution == convolution
    operator = graph_learner.layers[0].message_passing
    assert isinstance(operator.conv_in, branch_type)
    assert isinstance(operator.conv_out, branch_type)
    assert line_graph_metrics_artifact_matches(
        tmp_path / setup.metrics_name,
        backend=GRAPH_LEARNING_DIRGNN,
        case_ids=["3"],
        modular_selection=selection.to_dict(),
        feature_alignment_spec=setup.feature_alignment_spec.to_dict(),
    )


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        ("contract_version", 0),
        (
            "stage_order",
            [
                "context_graph_encoder",
                "position_deepsets",
                "component_edge_readout",
                "support_deepsets",
                "classifier",
            ],
        ),
        ("downstream_pipeline", "legacy_component_edge_classifier"),
        ("component_edge_readout", "post_pool_component_edge_readout"),
    ],
)
def test_component_edge_pipeline_contract_rejects_semantic_drift(
    tmp_path,
    field_name,
    invalid_value,
):
    setup, selection, _ = _save_dirgnn_component_checkpoint(tmp_path)
    checkpoint_path = tmp_path / setup.checkpoint_name
    checkpoint_payload = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    checkpoint_payload[COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD][field_name] = (
        invalid_value
    )
    torch.save(checkpoint_payload, checkpoint_path)
    with pytest.raises(
        ValueError,
        match=f"pipeline setting {field_name!r}",
    ):
        load_line_graph_backend_setup_from_checkpoint(checkpoint_path, device="cpu")

    metrics_path = tmp_path / setup.metrics_name
    metrics_payload = json.loads(metrics_path.read_text())
    metrics_payload[COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD][field_name] = invalid_value
    metrics_path.write_text(json.dumps(metrics_payload) + "\n")
    assert not line_graph_metrics_artifact_matches(
        metrics_path,
        backend=GRAPH_LEARNING_DIRGNN,
        case_ids=["3"],
        modular_selection=selection.to_dict(),
        feature_alignment_spec=setup.feature_alignment_spec.to_dict(),
    )


def test_dirgnn_component_checkpoint_metadata_roundtrips(tmp_path):
    setup, selection, artifacts = _save_dirgnn_component_checkpoint(
        tmp_path,
        hidden_dim=16,
    )

    checkpoint_payload, loaded_setup = load_line_graph_backend_setup_from_checkpoint(
        tmp_path / setup.checkpoint_name,
        device="cpu",
    )

    assert setup.run_label == "dirgnn_raw_feature_attention_no_edges"
    assert (
        setup.checkpoint_name == "line_graph_dirgnn_raw_feature_attention_no_edges.pt"
    )
    assert checkpoint_payload["backend"] == GRAPH_LEARNING_DIRGNN
    assert (
        checkpoint_payload["modular_selection"]["graph_learning"]
        == GRAPH_LEARNING_DIRGNN
    )
    assert checkpoint_payload["graph_connectivity"] == GRAPH_CONNECTIVITY_NO_EDGES
    assert checkpoint_payload[DIRGNN_OPERATOR_CONTRACT_FIELD] == {
        "operator_contract_version": 3,
        "operator_identity": "pyg_dirgnn_graphconv",
        "torch_geometric_version": torch_geometric.__version__,
        "direction_alpha": 0.5,
        "aggregation": "add",
        "neighbor_bias": False,
        "root_bias": True,
        "root_policy": "one_shared_root",
        "relation_partition_policy": "canonical_one_way_reverse_once_sum",
        "signed_edge_policy": "raw_signed_same_for_reverse",
    }
    assert DIRGNN_OPERATOR_CONTRACT_VERSION == 3
    assert (
        artifacts.dirgnn_operator_contract
        == (checkpoint_payload[DIRGNN_OPERATOR_CONTRACT_FIELD])
    )
    assert loaded_setup.backend == GRAPH_LEARNING_DIRGNN
    assert loaded_setup.modular_selection == selection
    assert isinstance(loaded_setup.model, FeatureAttentionLineGraphClassifier)
    assert isinstance(loaded_setup.model.graph_learner, DirGNNLineGraphClassifier)

    metrics_payload = json.loads((tmp_path / setup.metrics_name).read_text())
    assert (
        metrics_payload[DIRGNN_OPERATOR_CONTRACT_FIELD]
        == (checkpoint_payload[DIRGNN_OPERATOR_CONTRACT_FIELD])
    )


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        ("operator_contract_version", 2),
        ("operator_identity", "local_dirgnn"),
        ("torch_geometric_version", "0.0.0"),
        ("direction_alpha", 1.0),
        ("aggregation", "mean"),
        ("neighbor_bias", True),
        ("root_bias", False),
        ("root_policy", "root_per_branch"),
        ("relation_partition_policy", "bidirectional_relations"),
        ("signed_edge_policy", "absolute_edge_weight"),
    ],
)
def test_dirgnn_checkpoint_rejects_operator_contract_mismatch(
    tmp_path,
    field_name,
    invalid_value,
):
    setup, _, _ = _save_dirgnn_component_checkpoint(
        tmp_path,
    )
    checkpoint_path = tmp_path / setup.checkpoint_name
    checkpoint_payload = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    checkpoint_payload[DIRGNN_OPERATOR_CONTRACT_FIELD][field_name] = invalid_value
    torch.save(checkpoint_payload, checkpoint_path)

    with pytest.raises(
        ValueError,
        match=f"DirGNN operator setting {field_name!r}",
    ):
        load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )


@pytest.mark.parametrize(
    ("field_mutation", "expected_missing", "expected_unexpected"),
    [
        ("missing", ["aggregation"], []),
        ("extra", [], ["unexpected_policy"]),
    ],
)
def test_dirgnn_checkpoint_rejects_wrong_operator_contract_field_set(
    tmp_path,
    field_mutation,
    expected_missing,
    expected_unexpected,
):
    setup, _, _ = _save_dirgnn_component_checkpoint(tmp_path)
    checkpoint_path = tmp_path / setup.checkpoint_name
    checkpoint_payload = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    operator_contract = checkpoint_payload[DIRGNN_OPERATOR_CONTRACT_FIELD]
    if field_mutation == "missing":
        operator_contract.pop("aggregation")
    else:
        operator_contract["unexpected_policy"] = "unsupported"
    torch.save(checkpoint_payload, checkpoint_path)

    with pytest.raises(
        ValueError, match="has the wrong operator setting fields"
    ) as error:
        load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )

    assert f"missing={expected_missing}" in str(error.value)
    assert f"unexpected={expected_unexpected}" in str(error.value)


@pytest.mark.parametrize("metadata", ({}, {"model_implementation_version": 2}))
def test_dirgnn_checkpoint_rejects_missing_operator_contract(tmp_path, metadata):
    checkpoint_path = tmp_path / "dirgnn.pt"
    torch.save(
        {"backend": GRAPH_LEARNING_DIRGNN, "state_dict": {}, **metadata},
        checkpoint_path,
    )
    with pytest.raises(ValueError, match="DirGNN checkpoint is missing"):
        load_line_graph_backend_setup_from_checkpoint(checkpoint_path, device="cpu")


def test_dirgnn_metrics_reuse_rejects_operator_contract_drift(tmp_path):
    setup, selection, _ = _save_dirgnn_component_checkpoint(
        tmp_path,
    )
    metrics_path = tmp_path / setup.metrics_name
    match_kwargs = {
        "backend": GRAPH_LEARNING_DIRGNN,
        "case_ids": ["3"],
        "modular_selection": selection.to_dict(),
        "feature_alignment_spec": setup.feature_alignment_spec.to_dict(),
    }
    assert line_graph_metrics_artifact_matches(metrics_path, **match_kwargs)

    metrics_payload = json.loads(metrics_path.read_text())
    metrics_payload[DIRGNN_OPERATOR_CONTRACT_FIELD] = current_dirgnn_operator_contract()
    metrics_payload[DIRGNN_OPERATOR_CONTRACT_FIELD]["aggregation"] = "mean"
    metrics_path.write_text(json.dumps(metrics_payload) + "\n")
    assert not line_graph_metrics_artifact_matches(metrics_path, **match_kwargs)


def test_dirgnn_component_graph_checkpoint_metadata_and_weights_roundtrip(
    tmp_path: Path,
) -> None:
    selection = _component_graph_selection(GRAPH_CONNECTIVITY_NO_EDGES)
    alignment_input_dim = _feature_attention_input_dim(
        FEATURE_CREATION_RAW,
        GRAPH_REPRESENTATION_COMPONENT_GRAPH,
    )
    setup = build_line_graph_backend(
        GRAPH_LEARNING_DIRGNN,
        hidden_dim=16,
        num_layers=2,
        num_heads=1,
        dropout=0.0,
        top_k=None,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        alignment_input_dim=alignment_input_dim,
        modular_selection=selection,
    )
    result = _train_result()

    save_line_graph_run(
        tmp_path,
        setup=setup,
        result=result,
        case_ids=["3"],
        trainer_args={
            "resolved_hparams": {
                "hidden_dim": 16,
                "num_layers": 2,
                "dropout": 0.0,
                "alignment_input_dim": alignment_input_dim,
            }
        },
        checkpoint_policy=CHECKPOINT_POLICY_BEST,
    )

    checkpoint_payload, loaded_setup = load_line_graph_backend_setup_from_checkpoint(
        tmp_path / setup.checkpoint_name,
        device="cpu",
    )

    assert checkpoint_payload["modular_selection"] == selection.to_dict()
    assert checkpoint_payload["graph_connectivity"] == GRAPH_CONNECTIVITY_NO_EDGES
    assert (
        checkpoint_payload[COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD][
            "component_edge_readout"
        ]
        == "ordered_component_node_endpoint_readout"
    )
    assert loaded_setup.modular_selection == selection
    assert isinstance(loaded_setup.model, FeatureAttentionComponentGraphClassifier)
    assert isinstance(
        loaded_setup.model.graph_learner,
        ComponentGraphDirGNNClassifier,
    )
    for name, expected in setup.model.state_dict().items():
        torch.testing.assert_close(
            loaded_setup.model.state_dict()[name],
            expected,
        )


def test_build_line_graph_backend_returns_expected_feature_attention_raw_line_contract():
    setup = build_line_graph_backend(
        "dagformer",
        hidden_dim=16,
        num_layers=2,
        num_heads=2,
        dropout=0.1,
        top_k=None,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        alignment_input_dim=12,
        modular_selection=ModularPipelineSelection(
            feature_creation=FEATURE_CREATION_RAW,
            feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            graph_representation=GRAPH_REPRESENTATION_LINE_DIGRAPH,
            graph_learning=GRAPH_LEARNING_DAGFORMER,
            graph_connectivity="observed_connectivity",
        ),
    )

    assert setup.backend == "dagformer"
    assert setup.modular_selection is not None
    assert setup.modular_selection.feature_creation == FEATURE_CREATION_RAW
    assert setup.top_k is None
    assert setup.feature_alignment_spec == FeatureAttentionAlignmentSpec(
        input_dim=12,
        feature_creation=FEATURE_CREATION_RAW,
        role_dim=2,
        role_slot_count=6,
    )
    assert (
        setup.feature_metadata.dynamic_payload_format
        == GROUPED_EDGE_COMPONENT_STATES_PAYLOAD_FORMAT
    )
    assert setup.checkpoint_name == "line_graph_dagformer_raw_feature_attention.pt"


def test_build_line_graph_backend_forwards_feature_attention_object_batch_size():
    setup = build_line_graph_backend(
        "dagformer",
        hidden_dim=16,
        num_layers=2,
        num_heads=2,
        dropout=0.1,
        top_k=None,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        alignment_input_dim=12,
        feature_attention_max_batch_size=4,
        modular_selection=ModularPipelineSelection(
            feature_creation=FEATURE_CREATION_RAW,
            feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            graph_representation=GRAPH_REPRESENTATION_LINE_DIGRAPH,
            graph_learning=GRAPH_LEARNING_DAGFORMER,
            graph_connectivity="observed_connectivity",
        ),
    )

    assert isinstance(setup.model, FeatureAttentionLineGraphClassifier)
    assert setup.model.aligner.config.max_batch_size == 4


def test_build_line_graph_backend_serializes_explicit_feature_attention_aligner_config():
    setup = build_line_graph_backend(
        "dagformer",
        hidden_dim=16,
        num_layers=2,
        num_heads=2,
        dropout=0.1,
        top_k=None,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        alignment_input_dim=12,
        feature_attention_num_layers=2,
        feature_attention_num_heads=2,
        modular_selection=ModularPipelineSelection(
            feature_creation=FEATURE_CREATION_RAW,
            feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            graph_representation=GRAPH_REPRESENTATION_LINE_DIGRAPH,
            graph_learning=GRAPH_LEARNING_DAGFORMER,
            graph_connectivity="observed_connectivity",
        ),
    )

    assert isinstance(setup.model, FeatureAttentionLineGraphClassifier)
    assert setup.model.aligner.config.num_layers == 2
    assert setup.model.aligner.config.resolved_num_heads == 2
    assert setup.feature_alignment_spec == FeatureAttentionAlignmentSpec(
        input_dim=12,
        feature_creation=FEATURE_CREATION_RAW,
        role_dim=2,
        role_slot_count=6,
        num_layers=2,
        num_heads=2,
    )


@pytest.mark.parametrize(
    ("feature_creation", "graph_representation", "expected_model_type"),
    [
        (
            FEATURE_CREATION_RAW,
            GRAPH_REPRESENTATION_LINE_DIGRAPH,
            FeatureAttentionLineGraphClassifier,
        ),
        (
            FEATURE_CREATION_RAW,
            GRAPH_REPRESENTATION_COMPONENT_GRAPH,
            FeatureAttentionComponentGraphClassifier,
        ),
    ],
)
def test_build_line_graph_backend_dispatches_all_maintained_feature_attention_models(
    feature_creation: str,
    graph_representation: str,
    expected_model_type: type[torch.nn.Module],
):
    alignment_input_dim = _feature_attention_input_dim(
        feature_creation,
        graph_representation,
    )
    setup = build_line_graph_backend(
        "dagformer",
        hidden_dim=16,
        num_layers=2,
        num_heads=2,
        dropout=0.1,
        top_k=None,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        alignment_input_dim=alignment_input_dim,
        modular_selection=ModularPipelineSelection(
            feature_creation=feature_creation,
            feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            graph_representation=graph_representation,
            graph_learning=GRAPH_LEARNING_DAGFORMER,
            graph_connectivity="observed_connectivity",
        ),
    )

    assert isinstance(setup.model, expected_model_type)
    assert setup.modular_selection is not None
    assert setup.modular_selection.feature_creation == feature_creation
    assert setup.modular_selection.graph_representation == graph_representation
    assert setup.feature_alignment_spec == FeatureAttentionAlignmentSpec(
        input_dim=alignment_input_dim,
        feature_creation=feature_creation,
        role_dim=2,
        role_slot_count=_feature_attention_slot_count(
            feature_creation,
            graph_representation,
        ),
        component_node_roles=graph_representation
        == GRAPH_REPRESENTATION_COMPONENT_GRAPH,
    )


def test_build_line_graph_backend_rejects_non_executable_modular_selection():
    with pytest.raises(ValueError, match="is not executable"):
        build_line_graph_backend(
            GRAPH_LEARNING_DIRGNN,
            hidden_dim=16,
            num_layers=2,
            num_heads=2,
            dropout=0.1,
            top_k=None,
            feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            alignment_input_dim=_feature_attention_input_dim(
                FEATURE_CREATION_RAW,
                GRAPH_REPRESENTATION_COMPONENT_GRAPH,
            ),
            modular_selection=ModularPipelineSelection(
                feature_creation=FEATURE_CREATION_RAW,
                feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                graph_representation="unsupported_graph",
                graph_learning=GRAPH_LEARNING_DIRGNN,
                graph_connectivity=GRAPH_CONNECTIVITY_FULLY_CONNECTED,
            ),
        )


def test_save_line_graph_run_persists_best_and_final_metrics(tmp_path):
    selection = _feature_attention_selection()
    setup = build_line_graph_backend(
        "dagformer",
        hidden_dim=16,
        num_layers=2,
        num_heads=2,
        dropout=0.1,
        top_k=None,
        alignment_input_dim=_feature_attention_input_dim(FEATURE_CREATION_RAW),
        modular_selection=selection,
    )
    result = LineGraphTrainResult(
        losses=[1.0, 0.5],
        train_history=[
            TrainSnapshot(step=1, metrics={"train/bce": 1.0}),
            TrainSnapshot(step=2, metrics={"train/bce": 0.5}),
        ],
        validation_history=[
            ValidationSnapshot(
                step=5,
                metrics={"cmd_minus_cpr": 0.8},
                case_metrics={
                    "3": {"auroc": 0.7},
                    "4": {"auroc": 0.9},
                },
                case_group_ids={"3": "group-a", "4": "group-b"},
            ),
            ValidationSnapshot(
                step=10,
                metrics={"cmd_minus_cpr": 0.4},
                case_metrics={
                    "3": {"auroc": 0.8},
                    "4": {"auroc": 1.0},
                },
                case_group_ids={"3": "group-a", "4": "group-b"},
            ),
        ],
        best_step=10,
        best_metric=0.4,
        final_loss=0.5,
        best_metrics={"cmd_minus_cpr": 0.4, "val_bce": 0.4},
        final_metrics={"cmd_minus_cpr": 0.8, "val_bce": 0.8},
        best_case_metrics={
            "3": {"auroc": 0.8},
            "4": {"auroc": 1.0},
        },
        final_case_metrics={
            "3": {"auroc": 0.7},
            "4": {"auroc": 0.9},
        },
        validation_case_group_ids={"3": "group-a", "4": "group-b"},
    )

    artifacts = save_line_graph_run(
        tmp_path,
        setup=setup,
        result=result,
        case_ids=["3", "4"],
        trainer_args={"backend": "dagformer"},
        checkpoint_policy=CHECKPOINT_POLICY_BEST,
    )

    metrics_payload = json.loads((tmp_path / setup.metrics_name).read_text())
    checkpoint_payload = torch.load(
        tmp_path / setup.checkpoint_name,
        map_location="cpu",
        weights_only=True,
    )
    assert artifacts.best_metrics["cmd_minus_cpr"] == 0.4
    assert metrics_payload["losses"] == [1.0, 0.5]
    assert metrics_payload["train_history"][0]["metrics"]["train/bce"] == 1.0
    assert metrics_payload["best_metrics"]["cmd_minus_cpr"] == 0.4
    assert metrics_payload["best_case_metrics"]["4"]["auroc"] == 1.0
    assert metrics_payload["final_metrics"]["cmd_minus_cpr"] == 0.8
    assert metrics_payload["final_case_metrics"]["3"]["auroc"] == 0.7
    assert metrics_payload["validation_history"][1]["case_metrics"]["3"]["auroc"] == 0.8
    assert metrics_payload["validation_case_group_ids"] == {
        "3": "group-a",
        "4": "group-b",
    }
    assert metrics_payload["trainer_config"]["backend"] == "dagformer"
    assert checkpoint_payload["support_reduce"] == "mean"
    assert checkpoint_payload["best_step"] == 10
    assert checkpoint_payload["best_case_metrics"]["3"]["auroc"] == 0.8
    assert checkpoint_payload["modular_selection"] == selection.to_dict()
    assert (
        checkpoint_payload["feature_alignment_spec"] == RAW_FEATURE_ATTENTION_SPEC_DICT
    )
    assert checkpoint_payload["feature_metadata"]["gradient_family"] == "single_point"
    assert artifacts.support_reduce == "mean"
    assert artifacts.run_label == "dagformer_raw_feature_attention"
    assert Path(artifacts.checkpoint_path).is_absolute()
    assert (
        artifacts.checkpoint_size_bytes
        == Path(artifacts.checkpoint_path).stat().st_size
    )
    assert (
        artifacts.checkpoint_sha256
        == hashlib.sha256(Path(artifacts.checkpoint_path).read_bytes()).hexdigest()
    )
    assert Path(artifacts.metrics_path).is_absolute()
    assert artifacts.modular_selection == selection.to_dict()
    assert artifacts.feature_alignment_spec == RAW_FEATURE_ATTENTION_SPEC_DICT
    assert artifacts.feature_metadata["representation_kind"] == "raw_component"


def _minimal_dagformer_run_for_config_validation():
    setup = build_line_graph_backend(
        GRAPH_LEARNING_DAGFORMER,
        hidden_dim=8,
        num_layers=1,
        num_heads=1,
        dropout=0.0,
        top_k=None,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        alignment_input_dim=_feature_attention_input_dim(FEATURE_CREATION_RAW),
        modular_selection=_feature_attention_selection(),
    )
    result = LineGraphTrainResult(
        losses=[1.0],
        train_history=[],
        validation_history=[],
        best_step=1,
        best_metric=0.5,
        final_loss=1.0,
        best_metrics={"auroc": 0.5},
        final_metrics={"auroc": 0.5},
    )
    return setup, result


def test_save_line_graph_run_rejects_removed_nested_hpo_config(
    tmp_path,
) -> None:
    setup, result = _minimal_dagformer_run_for_config_validation()

    with pytest.raises(ValueError, match="hpo_selection.config.dagformer_tau"):
        save_line_graph_run(
            tmp_path,
            setup=setup,
            result=result,
            case_ids=["3"],
            trainer_args={
                "backend": GRAPH_LEARNING_DAGFORMER,
                "hpo_selection": {
                    "config": {"dagformer_tau": 1.0},
                },
            },
            checkpoint_policy=CHECKPOINT_POLICY_BEST,
        )

    assert not (tmp_path / setup.checkpoint_name).exists()
    assert not (tmp_path / setup.metrics_name).exists()


def test_checkpoint_reload_rejects_removed_nested_hpo_config(
    tmp_path,
) -> None:
    setup, result = _minimal_dagformer_run_for_config_validation()
    save_line_graph_run(
        tmp_path,
        setup=setup,
        result=result,
        case_ids=["3"],
        trainer_args={
            "backend": GRAPH_LEARNING_DAGFORMER,
            "hpo_selection": {"config": {"hidden_dim": 8}},
        },
        checkpoint_policy=CHECKPOINT_POLICY_BEST,
    )
    checkpoint_path = tmp_path / setup.checkpoint_name
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    checkpoint["trainer_config"]["hpo_selection"]["config"][
        "dagformer_attention_backend"
    ] = "factorized"
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(
        ValueError,
        match="hpo_selection.config.dagformer_attention_backend",
    ):
        load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )


def test_save_line_graph_run_can_skip_model_checkpoint_and_writes_metrics_atomically(
    tmp_path,
):
    setup = _dagformer_setup()
    result = LineGraphTrainResult(
        losses=[1.0],
        train_history=[],
        validation_history=[],
        best_step=1,
        best_metric=0.5,
        final_loss=1.0,
        best_metrics={"auroc": 0.5},
        final_metrics={"auroc": 0.5},
    )

    with patch.object(
        line_graph_experiment,
        "atomic_write_text",
        wraps=line_graph_experiment.atomic_write_text,
    ) as atomic_writer:
        artifacts = save_line_graph_run(
            tmp_path,
            setup=setup,
            result=result,
            case_ids=["3"],
            trainer_args={"backend": "dagformer"},
            checkpoint_policy=CHECKPOINT_POLICY_NONE,
        )

    metrics_payload = json.loads((tmp_path / setup.metrics_name).read_text())
    atomic_writer.assert_called_once()
    assert atomic_writer.call_args.args[0] == tmp_path / setup.metrics_name
    assert json.loads(atomic_writer.call_args.args[1]) == metrics_payload
    assert atomic_writer.call_args.args[1].endswith("\n")
    assert atomic_writer.call_args.kwargs == {}
    assert list(tmp_path.glob(f".{setup.metrics_name}.*.tmp")) == []
    assert not (tmp_path / setup.checkpoint_name).exists()
    assert artifacts.checkpoint_saved is False
    assert artifacts.checkpoint_policy == CHECKPOINT_POLICY_NONE
    assert metrics_payload["checkpoint_saved"] is False
    assert metrics_payload["checkpoint_policy"] == CHECKPOINT_POLICY_NONE


def test_save_line_graph_run_persists_modular_selection_for_dagformer(tmp_path):
    selection = _feature_attention_selection()
    setup = build_line_graph_backend(
        "dagformer",
        hidden_dim=16,
        num_layers=2,
        num_heads=2,
        dropout=0.1,
        top_k=None,
        alignment_input_dim=_feature_attention_input_dim(FEATURE_CREATION_RAW),
        modular_selection=selection,
    )
    result = _train_result()

    artifacts = save_line_graph_run(
        tmp_path,
        setup=setup,
        result=result,
        case_ids=["3"],
        trainer_args={
            "backend": "dagformer",
            "hidden_dim": 16,
            "num_layers": 2,
            "num_heads": 2,
            "dropout": 0.1,
            "feature_alignment": FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            "alignment_input_dim": 12,
            "feature_attention_role_dim": 2,
        },
        checkpoint_policy=CHECKPOINT_POLICY_BEST,
    )

    checkpoint_payload = torch.load(
        tmp_path / setup.checkpoint_name,
        map_location="cpu",
        weights_only=True,
    )
    metrics_payload = json.loads((tmp_path / setup.metrics_name).read_text())

    expected = selection.to_dict()
    assert checkpoint_payload["modular_selection"] == expected
    assert (
        checkpoint_payload["feature_alignment_spec"] == RAW_FEATURE_ATTENTION_SPEC_DICT
    )
    assert metrics_payload["modular_selection"] == expected
    assert metrics_payload["feature_alignment_spec"] == RAW_FEATURE_ATTENTION_SPEC_DICT
    assert artifacts.modular_selection == expected
    assert artifacts.feature_alignment_spec == RAW_FEATURE_ATTENTION_SPEC_DICT


def _save_default_line_graph_checkpoint(tmp_path):
    setup = _dagformer_setup()
    result = _train_result()
    save_line_graph_run(
        tmp_path,
        setup=setup,
        result=result,
        case_ids=["3"],
        trainer_args={
            "backend": "dagformer",
            "hidden_dim": 16,
            "num_layers": 2,
            "num_heads": 2,
            "dropout": 0.1,
            "feature_alignment": FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            "alignment_input_dim": 12,
            "feature_attention_role_dim": 2,
        },
        checkpoint_policy=CHECKPOINT_POLICY_BEST,
    )
    return tmp_path / setup.checkpoint_name


def test_load_line_graph_backend_setup_from_checkpoint_rehydrates_feature_alignment_spec(
    tmp_path,
):
    setup = build_line_graph_backend(
        "dagformer",
        hidden_dim=16,
        num_layers=2,
        num_heads=2,
        dropout=0.1,
        top_k=None,
        alignment_input_dim=_feature_attention_input_dim(FEATURE_CREATION_RAW),
        modular_selection=_feature_attention_selection(),
    )
    result = _train_result()

    artifacts = save_line_graph_run(
        tmp_path,
        setup=setup,
        result=result,
        case_ids=["3"],
        trainer_args={
            "backend": "dagformer",
            "hidden_dim": 16,
            "num_layers": 2,
            "num_heads": 2,
            "dropout": 0.1,
            "feature_alignment": FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            "alignment_input_dim": 12,
            "feature_attention_role_dim": 2,
        },
        checkpoint_policy=CHECKPOINT_POLICY_BEST,
    )

    checkpoint_payload, loaded_setup = load_line_graph_backend_setup_from_checkpoint(
        tmp_path / setup.checkpoint_name,
        device="cpu",
    )

    assert (
        checkpoint_payload["feature_alignment_spec"] == RAW_FEATURE_ATTENTION_SPEC_DICT
    )
    assert loaded_setup.feature_alignment_spec == setup.feature_alignment_spec
    assert artifacts.feature_alignment_spec == RAW_FEATURE_ATTENTION_SPEC_DICT


def test_load_line_graph_backend_setup_from_checkpoint_rehydrates_feature_attention_contract(
    tmp_path,
):
    selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_representation=GRAPH_REPRESENTATION_LINE_DIGRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity="observed_connectivity",
    )
    setup = build_line_graph_backend(
        "dagformer",
        hidden_dim=16,
        num_layers=1,
        num_heads=1,
        dropout=0.0,
        top_k=None,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        alignment_input_dim=12,
        feature_attention_max_batch_size=4,
        modular_selection=selection,
    )
    result = _train_result()

    artifacts = save_line_graph_run(
        tmp_path,
        setup=setup,
        result=result,
        case_ids=["3"],
        trainer_args={
            "backend": "dagformer",
            "hidden_dim": 16,
            "num_layers": 1,
            "num_heads": 1,
            "dropout": 0.0,
            "feature_alignment": FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            "alignment_input_dim": 12,
            "feature_attention_role_dim": 2,
            "feature_attention_max_batch_size": 4,
            "modular_selection": selection.to_dict(),
        },
        checkpoint_policy=CHECKPOINT_POLICY_BEST,
    )

    checkpoint_payload, loaded_setup = load_line_graph_backend_setup_from_checkpoint(
        tmp_path / setup.checkpoint_name,
        device="cpu",
    )

    assert checkpoint_payload["modular_selection"] == selection.to_dict()
    assert checkpoint_payload["feature_alignment_spec"] == {
        "alignment_kind": FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        "input_dim": 12,
        "feature_creation": FEATURE_CREATION_RAW,
        "role_dim": 2,
        "role_slot_count": 6,
        "feature_attention_contract": (
            FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE
        ),
    }
    assert isinstance(loaded_setup.model, FeatureAttentionLineGraphClassifier)
    assert loaded_setup.model.aligner.config.max_batch_size == 4
    assert loaded_setup.modular_selection == selection
    assert artifacts.modular_selection == selection.to_dict()


def test_load_line_graph_backend_setup_from_checkpoint_rejects_missing_feature_attention_hparams(
    tmp_path,
):
    selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_representation=GRAPH_REPRESENTATION_LINE_DIGRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity="observed_connectivity",
    )
    setup = build_line_graph_backend(
        "dagformer",
        hidden_dim=16,
        num_layers=1,
        num_heads=1,
        dropout=0.0,
        top_k=None,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        alignment_input_dim=12,
        feature_attention_max_batch_size=4,
        feature_attention_role_dim=2,
        feature_attention_num_layers=2,
        feature_attention_num_heads=2,
        modular_selection=selection,
    )
    result = _train_result()

    save_line_graph_run(
        tmp_path,
        setup=setup,
        result=result,
        case_ids=["3"],
        trainer_args={
            "backend": "dagformer",
            "hidden_dim": 16,
            "num_layers": 1,
            "num_heads": 1,
            "dropout": 0.0,
            "feature_alignment": FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            "alignment_input_dim": 12,
            "feature_attention_max_batch_size": 4,
            "feature_attention_role_dim": 2,
            "feature_attention_num_layers": 2,
            "feature_attention_num_heads": 2,
            "modular_selection": selection.to_dict(),
        },
        checkpoint_policy=CHECKPOINT_POLICY_BEST,
    )
    checkpoint_path = tmp_path / setup.checkpoint_name
    checkpoint_payload = torch.load(checkpoint_path, map_location="cpu")
    checkpoint_payload["feature_alignment_spec"].pop("num_layers")
    checkpoint_payload["feature_alignment_spec"].pop("num_heads")
    torch.save(checkpoint_payload, checkpoint_path)

    with pytest.raises(
        ValueError,
        match="feature_alignment_spec.num_layers is required",
    ):
        load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )


def test_load_line_graph_backend_setup_from_checkpoint_rejects_non_default_topk_modular_selection(
    tmp_path,
):
    selection = _feature_attention_selection()
    setup = build_line_graph_backend(
        "dagformer",
        hidden_dim=16,
        num_layers=2,
        num_heads=2,
        dropout=0.1,
        top_k=None,
        alignment_input_dim=_feature_attention_input_dim(FEATURE_CREATION_RAW),
        modular_selection=selection,
    )
    result = _train_result()

    save_line_graph_run(
        tmp_path,
        setup=setup,
        result=result,
        case_ids=["3"],
        trainer_args={
            "backend": "dagformer",
            "hidden_dim": 16,
            "num_layers": 2,
            "num_heads": 2,
            "dropout": 0.1,
            "feature_alignment": FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            "alignment_input_dim": 12,
            "feature_attention_role_dim": 2,
        },
        checkpoint_policy=CHECKPOINT_POLICY_BEST,
    )

    checkpoint_path = tmp_path / setup.checkpoint_name
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    non_default_selection = replace(
        selection,
        feature_alignment="top_k_truncation",
    )
    checkpoint["modular_selection"] = non_default_selection.to_dict()
    checkpoint[COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD] = (
        current_component_edge_pipeline_contract(non_default_selection)
    )
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ValueError, match="is not executable"):
        load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )


def test_load_line_graph_backend_setup_from_checkpoint_rejects_graph_connectivity_mismatch(
    tmp_path,
):
    setup = _dagformer_setup()
    result = _train_result()

    save_line_graph_run(
        tmp_path,
        setup=setup,
        result=result,
        case_ids=["3"],
        trainer_args={
            "backend": "dagformer",
            "hidden_dim": 16,
            "num_layers": 2,
            "num_heads": 2,
            "dropout": 0.1,
            "feature_alignment": FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            "alignment_input_dim": 12,
            "feature_attention_role_dim": 2,
        },
        checkpoint_policy=CHECKPOINT_POLICY_BEST,
    )

    checkpoint_path = tmp_path / setup.checkpoint_name
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint["graph_connectivity"] = GRAPH_CONNECTIVITY_NO_EDGES
    checkpoint["is_graph_agnostic_control"] = True
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ValueError, match="graph_connectivity disagrees"):
        load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )


def test_load_line_graph_backend_setup_from_checkpoint_rejects_removed_svd_processing(
    tmp_path,
):
    setup = _dagformer_setup()
    result = _train_result()

    save_line_graph_run(
        tmp_path,
        setup=setup,
        result=result,
        case_ids=["3"],
        trainer_args={
            "backend": "dagformer",
            "hidden_dim": 16,
            "num_layers": 2,
            "num_heads": 2,
            "dropout": 0.1,
            "feature_alignment": FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            "alignment_input_dim": 12,
            "feature_attention_role_dim": 2,
        },
        checkpoint_policy=CHECKPOINT_POLICY_BEST,
    )

    checkpoint_path = tmp_path / setup.checkpoint_name
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint["svd_processing"] = "signnet_svd_pe"
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(
        ValueError,
        match=(
            r"Unsupported checkpoint svd_processing: 'signnet_svd_pe'\. "
            r"Supported: 'no_svd'\."
        ),
    ):
        load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )


def test_load_line_graph_backend_setup_from_checkpoint_rejects_legacy_selection_without_graph_connectivity(
    tmp_path,
):
    setup = _dagformer_setup()
    result = _train_result()

    save_line_graph_run(
        tmp_path,
        setup=setup,
        result=result,
        case_ids=["3"],
        trainer_args={
            "backend": "dagformer",
            "hidden_dim": 16,
            "num_layers": 2,
            "num_heads": 2,
            "dropout": 0.1,
            "feature_alignment": FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            "alignment_input_dim": 12,
            "feature_attention_role_dim": 2,
        },
        checkpoint_policy=CHECKPOINT_POLICY_BEST,
    )

    checkpoint_path = tmp_path / setup.checkpoint_name
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint["modular_selection"].pop("graph_connectivity")
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(
        ValueError, match="modular_selection metadata is missing graph_connectivity"
    ):
        load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )


def test_load_line_graph_backend_setup_from_checkpoint_rejects_legacy_trainer_selection_without_graph_connectivity(
    tmp_path,
):
    checkpoint_path = _save_default_line_graph_checkpoint(tmp_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint["trainer_config"]["modular_selection"] = dict(
        checkpoint["modular_selection"]
    )
    checkpoint["trainer_config"]["modular_selection"].pop("graph_connectivity")
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ValueError, match="trainer_config modular_selection"):
        load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )


def test_load_line_graph_backend_setup_from_checkpoint_rejects_trainer_selection_mismatch(
    tmp_path,
):
    checkpoint_path = _save_default_line_graph_checkpoint(tmp_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint["trainer_config"]["modular_selection"] = dict(
        checkpoint["modular_selection"]
    )
    checkpoint["trainer_config"]["modular_selection"]["graph_connectivity"] = (
        GRAPH_CONNECTIVITY_NO_EDGES
    )
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ValueError, match="disagrees with top-level modular_selection"):
        load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )


def test_load_line_graph_backend_setup_from_checkpoint_rejects_hpo_selection_mismatch(
    tmp_path,
):
    checkpoint_path = _save_default_line_graph_checkpoint(tmp_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    stale_hpo_selection = dict(checkpoint["modular_selection"])
    stale_hpo_selection["graph_connectivity"] = GRAPH_CONNECTIVITY_NO_EDGES
    checkpoint["trainer_config"]["hpo_selection"] = {
        "modular_selection": stale_hpo_selection,
        "graph_connectivity": GRAPH_CONNECTIVITY_OBSERVED,
        "protocol": {
            "modular_selection": stale_hpo_selection,
            "graph_connectivity": GRAPH_CONNECTIVITY_OBSERVED,
        },
    }
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ValueError, match="hpo_selection modular_selection disagrees"):
        load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )


def test_load_line_graph_backend_setup_from_checkpoint_requires_graph_connectivity_metadata(
    tmp_path,
):
    checkpoint_path = _save_default_line_graph_checkpoint(tmp_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint.pop("graph_connectivity")
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ValueError, match="missing graph_connectivity"):
        load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )


def test_load_line_graph_backend_setup_from_checkpoint_requires_modular_selection_metadata(
    tmp_path,
):
    checkpoint_path = _save_default_line_graph_checkpoint(tmp_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint.pop("modular_selection")
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ValueError, match="missing modular_selection"):
        load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )


def test_load_line_graph_backend_setup_from_checkpoint_rejects_empty_graph_connectivity_metadata(
    tmp_path,
):
    checkpoint_path = _save_default_line_graph_checkpoint(tmp_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint["graph_connectivity"] = ""
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ValueError, match="graph_connectivity metadata"):
        load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )


@pytest.mark.parametrize("graph_connectivity", ("", "observed"))
def test_load_line_graph_backend_setup_from_checkpoint_rejects_noncanonical_selection_graph_connectivity(
    tmp_path,
    graph_connectivity: str,
):
    checkpoint_path = _save_default_line_graph_checkpoint(tmp_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint["modular_selection"]["graph_connectivity"] = graph_connectivity
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(
        ValueError, match="top-level modular_selection.graph_connectivity"
    ):
        load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )


def test_load_line_graph_backend_setup_from_checkpoint_rejects_string_graph_agnostic_flag(
    tmp_path,
):
    checkpoint_path = _save_default_line_graph_checkpoint(tmp_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint["is_graph_agnostic_control"] = "false"
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ValueError, match="is_graph_agnostic_control metadata"):
        load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )


def test_load_line_graph_backend_setup_from_checkpoint_rejects_feature_metadata_contract_drift(
    tmp_path,
):
    setup = _dagformer_setup()
    result = _train_result()

    save_line_graph_run(
        tmp_path,
        setup=setup,
        result=result,
        case_ids=["3"],
        trainer_args={},
        checkpoint_policy=CHECKPOINT_POLICY_BEST,
    )

    checkpoint_path = tmp_path / setup.checkpoint_name
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint["feature_metadata"] = FeatureBankMetadata().to_metadata_dict() | {
        "gradient_family": "clean_corrupted"
    }
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(
        ValueError,
        match="FeatureGradientFamily",
    ):
        load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )


def test_load_line_graph_backend_setup_from_checkpoint_rejects_missing_feature_metadata(
    tmp_path,
):
    setup = _dagformer_setup()
    result = _train_result()

    save_line_graph_run(
        tmp_path,
        setup=setup,
        result=result,
        case_ids=["3"],
        trainer_args={},
        checkpoint_policy=CHECKPOINT_POLICY_BEST,
    )

    checkpoint_path = tmp_path / setup.checkpoint_name
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint.pop("feature_metadata", None)
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(
        ValueError,
        match="Checkpoint is missing feature_metadata",
    ):
        load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )


def test_line_graph_metrics_artifact_matches_requires_matching_hpo_selection(tmp_path):
    metrics_path = tmp_path / "line_graph_dagformer_metrics.json"
    payload = {
        "backend": "dagformer",
        DAGFORMER_OPERATOR_CONTRACT_FIELD: current_dagformer_operator_contract(),
        COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: (
            current_component_edge_pipeline_contract(
                default_modular_pipeline_selection()
            )
        ),
        "case_ids": ["3", "4"],
        "modular_selection": default_modular_pipeline_selection().to_dict(),
        "graph_connectivity": GRAPH_CONNECTIVITY_OBSERVED,
        "is_graph_agnostic_control": False,
        "trainer_config": {
            "hpo_selection": {
                "backend": "dagformer",
                "config": {"top_k": 8},
                "protocol": {
                    "case_ids": ["3", "4"],
                    "modular_selection": default_modular_pipeline_selection().to_dict(),
                    "graph_connectivity": GRAPH_CONNECTIVITY_OBSERVED,
                    "is_graph_agnostic_control": False,
                },
            }
        },
    }
    metrics_path.write_text(json.dumps(payload) + "\n")

    assert line_graph_metrics_artifact_matches(
        metrics_path,
        backend="dagformer",
        case_ids=["3", "4"],
        modular_selection=default_modular_pipeline_selection().to_dict(),
        hpo_selection={
            "backend": "dagformer",
            "config": {"top_k": 8},
            "protocol": {
                "case_ids": ["3", "4"],
                "modular_selection": default_modular_pipeline_selection().to_dict(),
                "graph_connectivity": GRAPH_CONNECTIVITY_OBSERVED,
                "is_graph_agnostic_control": False,
            },
        },
    )
    assert not line_graph_metrics_artifact_matches(
        metrics_path,
        backend="dagformer",
        case_ids=["3", "4"],
        modular_selection=default_modular_pipeline_selection().to_dict(),
        hpo_selection={
            "backend": "dagformer",
            "config": {"top_k": 16},
            "protocol": {
                "case_ids": ["3", "4"],
                "modular_selection": default_modular_pipeline_selection().to_dict(),
                "graph_connectivity": GRAPH_CONNECTIVITY_OBSERVED,
                "is_graph_agnostic_control": False,
            },
        },
    )

    stale_selection = deepcopy(payload["trainer_config"]["hpo_selection"])
    stale_selection["config"]["dagformer_attention_backend"] = "factorized"
    payload["trainer_config"]["hpo_selection"] = stale_selection
    metrics_path.write_text(json.dumps(payload) + "\n")
    assert not line_graph_metrics_artifact_matches(
        metrics_path,
        backend="dagformer",
        case_ids=["3", "4"],
        modular_selection=default_modular_pipeline_selection().to_dict(),
        hpo_selection=stale_selection,
    )


def test_preflight_support_pool_contracts_wraps_store_errors():
    store = SimpleNamespace(
        manifest=FeatureBankCaseManifest(
            benchmark="interpbench",
            case_id="broken",
            feature_version=DEMO_FEATURE_VERSION,
            graph=FeatureBankGraphSpec(
                relative_path="graph.pt", num_nodes=1, num_edges=1
            ),
            shards=(),
            metadata={},
        ),
        load_raw_graph=lambda: object(),
        load_pool_payload=(
            lambda pool, *, cacheable=True: (_ for _ in ()).throw(
                ValueError("bad grouped payload")
            )
        ),
    )

    with pytest.raises(RuntimeError, match="Support pool check failed"):
        preflight_support_pool_contracts(
            {"broken": store}, splits=(FeatureBankSplit.TRAIN,)
        )


def test_preflight_support_pool_contracts_validates_grouped_payloads_uncached(
    monkeypatch,
):
    calls: list[tuple[object, object]] = []
    load_calls: list[tuple[object, bool]] = []
    raw_graph = object()
    payload = {"x": torch.tensor([1])}

    def load_pool_payload(pool, *, cacheable=True):
        load_calls.append((pool, cacheable))
        return payload

    store = SimpleNamespace(
        manifest=FeatureBankCaseManifest(
            benchmark="interpbench",
            case_id="ok",
            feature_version=DEMO_FEATURE_VERSION,
            graph=FeatureBankGraphSpec(
                relative_path="graph.pt", num_nodes=1, num_edges=1
            ),
            shards=(),
            metadata={},
        ),
        load_raw_graph=lambda: raw_graph,
        load_pool_payload=load_pool_payload,
    )

    monkeypatch.setattr(
        "mi.importance.training.graph_learner.load_grouped_edge_dynamic_payload",
        lambda seen_graph, seen_payload: calls.append((seen_graph, seen_payload)),
    )

    preflight_support_pool_contracts({"ok": store}, splits=(FeatureBankSplit.TRAIN,))

    assert calls == [(raw_graph, payload)]
    assert load_calls == [(FeatureBankPool.TRAIN_SUPPORT, False)]


def test_preflight_support_pool_contracts_does_not_materialize_runtime_store():
    store = SimpleNamespace(
        manifest=FeatureBankCaseManifest(
            benchmark="interpbench",
            case_id="runtime",
            feature_version=DEMO_FEATURE_VERSION,
            graph=FeatureBankGraphSpec(
                relative_path="runtime/graph.pt",
                num_nodes=0,
                num_edges=0,
            ),
            shards=(
                FeatureBankShard(
                    pool=FeatureBankPool.TRAIN_SUPPORT,
                    relative_path="runtime/train_support.pt",
                    example_count=4,
                    tensors=(),
                ),
            ),
            metadata={"feature_source": "runtime_interpbench"},
        ),
        load_raw_graph=lambda: (_ for _ in ()).throw(
            AssertionError("runtime preflight should not materialize the graph")
        ),
        load_pool_payload=lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("runtime preflight should not materialize support tensors")
        ),
    )

    preflight_support_pool_contracts(
        {"runtime": store}, splits=(FeatureBankSplit.TRAIN,)
    )


def test_preflight_support_pool_contracts_materializes_interpbench_sampled_eval(
    monkeypatch,
):
    eval_calls: list[tuple[FeatureBankSplit, int, int | None, str]] = []

    store = SimpleNamespace(
        manifest=FeatureBankCaseManifest(
            benchmark="interpbench",
            case_id="ok",
            feature_version=DEMO_FEATURE_VERSION,
            graph=FeatureBankGraphSpec(
                relative_path="graph.pt", num_nodes=1, num_edges=1
            ),
            shards=(),
            metadata={},
        ),
        load_raw_graph=lambda: object(),
        preflight_interpbench_eval_support_payload=lambda split, *, example_count, batch_size=None, device="cpu": (
            eval_calls.append((split, example_count, batch_size, str(device)))
        ),
    )

    monkeypatch.setattr(
        "mi.importance.training.graph_learner.load_grouped_edge_dynamic_payload",
        lambda _raw_graph, _payload: (_ for _ in ()).throw(
            AssertionError("cached shard loader should not run for sampled eval")
        ),
    )

    preflight_support_pool_contracts(
        {"ok": store},
        splits=(FeatureBankSplit.VAL,),
        interpbench_eval_example_count=100,
        batch_size=7,
        device="cuda",
    )

    assert eval_calls == [(FeatureBankSplit.VAL, 100, 7, "cuda")]


def test_preflight_support_pool_contracts_materializes_runtime_sampled_eval_before_eval():
    eval_calls: list[tuple[FeatureBankSplit, int, int | None, str]] = []

    store = SimpleNamespace(
        manifest=FeatureBankCaseManifest(
            benchmark="interpbench",
            case_id="runtime",
            feature_version=DEMO_FEATURE_VERSION,
            graph=FeatureBankGraphSpec(
                relative_path="runtime/graph.pt",
                num_nodes=0,
                num_edges=0,
            ),
            shards=(
                FeatureBankShard(
                    pool=FeatureBankPool.VAL_SUPPORT,
                    relative_path="runtime/val_support.pt",
                    example_count=4,
                    tensors=(),
                ),
            ),
            metadata={"feature_source": "runtime_interpbench"},
        ),
        load_raw_graph=lambda: (_ for _ in ()).throw(
            AssertionError("runtime sampled-eval preflight should use eval hook")
        ),
        load_pool_payload=lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("runtime sampled-eval preflight should not use fixed pools")
        ),
        preflight_interpbench_eval_support_payload=lambda split, *, example_count, batch_size=None, device="cpu": (
            eval_calls.append((split, example_count, batch_size, str(device)))
        ),
    )

    preflight_support_pool_contracts(
        {"runtime": store},
        splits=(FeatureBankSplit.VAL,),
        interpbench_eval_example_count=100,
        batch_size=7,
        device="cuda",
    )

    assert eval_calls == [(FeatureBankSplit.VAL, 100, 7, "cuda")]


def _manifest_for_case(
    case_id: str,
    *pools: FeatureBankPool,
    benchmark: str = "interpbench",
    feature_version: str = DEMO_FEATURE_VERSION,
) -> FeatureBankCaseManifest:
    return FeatureBankCaseManifest(
        benchmark=benchmark,
        case_id=case_id,
        feature_version=feature_version,
        graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=1, num_edges=1),
        shards=tuple(
            FeatureBankShard(
                pool=pool,
                relative_path=f"{pool.value}.pt",
                example_count=1,
                tensors=(
                    FeatureTensorSpec(key="clean_inputs", shape=(1, 2), dtype="int64"),
                ),
            )
            for pool in pools
        ),
        metadata={},
    )


def test_select_case_stores_rejects_incomplete_requested_splits(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    write_feature_bank_manifest(
        layout,
        _manifest_for_case(
            "gpt2_ioi",
            FeatureBankPool.VAL_SUPPORT,
            FeatureBankPool.VAL_QUERY,
        ),
    )

    with pytest.raises(
        RuntimeError, match="Requested feature bank cases are incomplete"
    ):
        select_case_stores(
            layout,
            benchmark="interpbench",
            case_ids=["gpt2_ioi"],
            required_splits=[FeatureBankSplit.VAL],
        )


def test_select_case_stores_rejects_mixed_feature_versions(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    write_feature_bank_manifest(
        layout,
        _manifest_for_case(
            "case_a",
            FeatureBankPool.VAL_SUPPORT,
            feature_version="demo_feature_version_a",
        ),
    )
    write_feature_bank_manifest(
        layout,
        FeatureBankCaseManifest(
            benchmark="interpbench",
            case_id="case_b",
            feature_version="demo_feature_version_b",
            graph=FeatureBankGraphSpec(
                relative_path="graph.pt", num_nodes=1, num_edges=1
            ),
            shards=(
                FeatureBankShard(
                    pool=FeatureBankPool.VAL_SUPPORT,
                    relative_path="val_support.pt",
                    example_count=1,
                    tensors=(
                        FeatureTensorSpec(
                            key="clean_inputs", shape=(1, 2), dtype="int64"
                        ),
                    ),
                ),
            ),
            metadata={},
        ),
    )

    with pytest.raises(ValueError, match="must share one feature_version"):
        select_case_stores(
            layout,
            benchmark="interpbench",
            case_ids=["case_a", "case_b"],
            required_pools=(FeatureBankPool.VAL_SUPPORT,),
        )


def test_validate_store_metadata_compatibility_rejects_gradient_family_mismatch():
    setup = _dagformer_setup()
    manifest = FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id="3",
        feature_version=DEMO_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=1, num_edges=1),
        shards=(),
        metadata=(
            FeatureBankMetadata().to_metadata_dict()
            | {"gradient_family": "clean_corrupted"}
        ),
    )
    stores = {"3": SimpleNamespace(manifest=manifest)}

    with pytest.raises(ValueError, match="FeatureGradientFamily"):
        validate_store_metadata_compatibility(stores, setup=setup)


def test_validate_store_metadata_compatibility_rejects_missing_contract_keys():
    setup = _dagformer_setup()
    manifest = FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id="3",
        feature_version=DEMO_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=1, num_edges=1),
        shards=(),
        metadata={"task_family": "tracr"},
    )
    stores = {"3": SimpleNamespace(manifest=manifest)}

    with pytest.raises(
        ValueError,
        match="is missing required feature bank metadata keys",
    ):
        validate_store_metadata_compatibility(stores, setup=setup)


@pytest.mark.parametrize(
    ("dynamic_payload_format", "is_compatible"),
    [
        (GROUPED_EDGE_COMPONENT_STATES_PAYLOAD_FORMAT, False),
        (GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT, True),
    ],
)
def test_validate_store_metadata_compatibility_for_raw_component_payload(
    dynamic_payload_format: str,
    is_compatible: bool,
) -> None:
    setup = build_line_graph_backend(
        "dagformer",
        hidden_dim=16,
        num_layers=2,
        num_heads=2,
        dropout=0.1,
        top_k=None,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        alignment_input_dim=12,
        modular_selection=ModularPipelineSelection(
            feature_creation=FEATURE_CREATION_RAW,
            feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            graph_representation=GRAPH_REPRESENTATION_COMPONENT_GRAPH,
            graph_learning=GRAPH_LEARNING_DAGFORMER,
            graph_connectivity="observed_connectivity",
        ),
    )
    manifest = FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id="3",
        feature_version=DEMO_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=1, num_edges=1),
        shards=(),
        metadata=FeatureBankMetadata(
            dynamic_payload_format=dynamic_payload_format,
        ).to_metadata_dict(),
    )
    stores = {"3": SimpleNamespace(manifest=manifest)}

    if is_compatible:
        validate_store_metadata_compatibility(stores, setup=setup)
    else:
        with pytest.raises(ValueError, match="Feature bank metadata does not match"):
            validate_store_metadata_compatibility(stores, setup=setup)


def test_validate_store_metadata_compatibility_accepts_complete_payload_for_line_path():
    setup = build_line_graph_backend(
        "dagformer",
        hidden_dim=16,
        num_layers=2,
        num_heads=2,
        dropout=0.1,
        top_k=None,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        alignment_input_dim=12,
        modular_selection=ModularPipelineSelection(
            feature_creation=FEATURE_CREATION_RAW,
            feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            graph_representation=GRAPH_REPRESENTATION_LINE_DIGRAPH,
            graph_learning=GRAPH_LEARNING_DAGFORMER,
            graph_connectivity="observed_connectivity",
        ),
    )
    manifest = FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id="3",
        feature_version=DEMO_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=1, num_edges=1),
        shards=(),
        metadata=FeatureBankMetadata(
            dynamic_payload_format=GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT,
        ).to_metadata_dict(),
    )
    stores = {"3": SimpleNamespace(manifest=manifest)}

    validate_store_metadata_compatibility(stores, setup=setup)


@pytest.mark.parametrize(
    ("metadata", "expected_fragment"),
    [
        (
            FeatureBankMetadata().to_metadata_dict()
            | {"representation_kind": "lifted_svd"},
            "FeatureRepresentationKind",
        ),
        (
            FeatureBankMetadata().to_metadata_dict()
            | {"support_structure": "hierarchical"},
            "FeatureSupportStructure",
        ),
        (
            FeatureBankMetadata().to_metadata_dict() | {"position_axis_kind": "pooled"},
            "FeaturePositionAxisKind",
        ),
        (
            FeatureBankMetadata().to_metadata_dict()
            | {"input_boundary_kind": "histogram"},
            "FeatureInputBoundaryKind",
        ),
        (
            FeatureBankMetadata().to_metadata_dict()
            | {"path_axis_kind": "explicit_bank"},
            "FeaturePathAxisKind",
        ),
        (
            FeatureBankMetadata(
                path_schedule="ig_inputs",
            ).to_metadata_dict(),
            "path_schedule",
        ),
        (
            FeatureBankMetadata(
                path_steps=8,
            ).to_metadata_dict(),
            "path_steps",
        ),
    ],
)
def test_validate_store_metadata_compatibility_rejects_other_contract_mismatches(
    metadata,
    expected_fragment,
):
    setup = _dagformer_setup()
    manifest = FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id="3",
        feature_version=DEMO_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=1, num_edges=1),
        shards=(),
        metadata=metadata,
    )
    stores = {"3": SimpleNamespace(manifest=manifest)}

    with pytest.raises(ValueError, match=expected_fragment):
        validate_store_metadata_compatibility(stores, setup=setup)
