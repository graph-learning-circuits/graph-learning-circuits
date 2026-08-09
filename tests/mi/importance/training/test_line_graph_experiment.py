from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch_geometric
from torch_geometric.nn import GATConv, GCNConv, GraphConv, SAGEConv

from config.line_graph_hpo import LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES
from mi.artifact_lock import build_artifact_lock_payload, write_artifact_lock
from mi.importance.training import line_graph_experiment
from mi.evaluation.mib_submission import MIBArtifactEvaluationContext
from mi.importance.training.line_graph_experiment import (
    CHECKPOINT_POLICY_BEST,
    CHECKPOINT_POLICY_NONE,
    COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD,
    DIRGNN_OPERATOR_CONTRACT_FIELD,
    DIRGNN_OPERATOR_CONTRACT_VERSION,
    DAGFORMER_OPERATOR_CONTRACT_FIELD,
    LineGraphBackendSetup,
    bind_dagformer_projection_contract,
    build_interpbench_validation_contexts,
    build_interpbench_validation_fns,
    build_mib_task_validation_contexts,
    build_mib_validation_contexts,
    build_line_graph_backend as _build_line_graph_backend,
    component_graph_evaluation_context_edge_budget_options,
    complete_case_ids_for_splits,
    configure_component_graph_evaluation_context_edge_budget,
    configure_component_evaluation_context_edge_budget,
    create_line_graph_trainer,
    current_component_edge_pipeline_contract,
    current_dirgnn_operator_contract,
    dagformer_operator_contract_is_compatible,
    dagformer_projection_manifest,
    dagformer_projection_manifest_identity,
    default_interpbench_test_case_ids,
    default_train_case_ids,
    evaluate_line_graph_case_store,
    evaluate_line_graph_setup,
    line_graph_metrics_artifact_matches,
    load_line_graph_backend_setup_from_checkpoint,
    prewarm_support_pool_caches,
    preflight_support_pool_contracts,
    resolve_support_pool_top_k,
    require_dagformer_projection_identity,
    require_factorized_checkpoint_dagformer_tau,
    require_factorized_operator_launch_ready,
    require_matching_dagformer_tau_carriers,
    required_mib_eval_feature_bank_pools,
    save_line_graph_run,
    select_case_stores,
    summarize_line_graph_evaluation,
    validate_store_metadata_compatibility,
    validate_dagformer_checkpoint_projection_manifest,
    validate_dagformer_projection_manifest,
    write_line_graph_evaluation,
    write_comparison_summary,
)
from mi.importance.feature_alignment import (
    FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE,
    FeatureAttentionAlignmentSpec,
)
from mi.importance.learned.backends.feature_attention_adapter import (
    FeatureAttentionComponentGraphClassifier,
    FeatureAttentionHeterographClassifier,
    FeatureAttentionLineGraphClassifier,
)
from mi.importance.learned.backends.factorized_attention import (
    DAGFORMER_ATTENTION_FACTORIZED,
    dagformer_candidate_a_operator_contract,
)
from mi.importance.learned.backends import (
    ComponentGraphDirGNNClassifier,
    DirGNNLineGraphClassifier,
    StructuralHeterographDAGformerClassifier,
    StructuralHeterographDirGNNClassifier,
)
from mi.importance.learned.backends.directed_graph_adapter import (
    DIRGNN_CONVOLUTION_GAT,
    DIRGNN_CONVOLUTION_GCN,
    DIRGNN_CONVOLUTION_SAGE,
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
    default_modular_pipeline_selection,
    ModularPipelineSelection,
)
from mi.data.feature_bank import (
    default_line_graph_feature_metadata,
    FeatureBankCaseManifest,
    FeatureBankGraphSpec,
    FeatureBankLayout,
    FeatureBankPool,
    GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT,
    GROUPED_EDGE_COMPONENT_STATES_PAYLOAD_FORMAT,
    FeatureBankShard,
    FeatureTensorSpec,
    LineGraphGradientFamily,
    LineGraphInputBoundaryKind,
    LineGraphPathAxisKind,
    LineGraphPositionAxisKind,
    LineGraphRepresentationKind,
    LineGraphSupportStructure,
    write_feature_bank_manifest,
)
from mi.data.line_graph_feature_bank import DensePromptPool, FeatureBankBehaviorPayload, LineGraphEpisode, LineGraphSplit
from mi.data.mib_localization_identity import (
    MIB_LOCALIZATION_IDENTITY_METADATA_FIELD,
    MIB_LOCALIZATION_PREFIX_RULE,
    MIB_LOCALIZATION_PUBLIC_TEST_ORDER,
    MIBLocalizationIdentity,
)
from mi.evaluation.official_mib_api import official_mib_source_identity
from mi.importance.training.line_graph_trainer import (
    LineGraphTrainResult,
    TrainSnapshot,
    ValidationSnapshot,
)

DEMO_FEATURE_VERSION = "demo_raw_feature_bank"

# The persisted alignment spec of the raw feature-attention default
# built with alignment_input_dim=12 (role_dim=2 over six raw role slots).
RAW_FEATURE_ATTENTION_SPEC_DICT = {
    "alignment_kind": FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    "input_dim": 12,
    "feature_attention_contract": (
        FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE
    ),
    "feature_creation": FEATURE_CREATION_RAW,
    "role_dim": 2,
    "role_slot_count": 6,
}


def _rehash_projection_manifest(manifest: dict[str, object]) -> dict[str, object]:
    payload = {
        key: value
        for key, value in manifest.items()
        if key not in {"bindings", "manifest_sha256"}
    }
    manifest["manifest_sha256"] = hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    return manifest


def _projection_manifest_model(
    *,
    wrapper_name: str,
    persistent: bool = True,
) -> torch.nn.Module:
    backbone = torch.nn.Module()
    backbone.convs = torch.nn.ModuleList()
    for layer_index in range(2):
        conv = torch.nn.Module()
        projection = torch.arange(90, dtype=torch.float32).reshape(30, 3)
        projection = projection + float(layer_index)
        conv.register_buffer(
            "_mi_factorized_projection",
            projection,
            persistent=persistent,
        )
        conv._mi_factorized_layer_index = layer_index
        conv._mi_factorized_projection_base_seed = 0
        conv._mi_factorized_projection_seed = layer_index
        conv._mi_factorized_random_feature_rank = 30
        conv._mi_factorized_head_dimension = 3
        backbone.convs.append(conv)
    wrapper = torch.nn.Module()
    wrapper.add_module(wrapper_name, backbone)
    return wrapper


def _factorized_identity_payload(
    *,
    dagformer_tau: float = 1.0,
) -> tuple[dict[str, object], torch.nn.Module]:
    model = _projection_manifest_model(wrapper_name="backbone")
    contract = bind_dagformer_projection_contract(
        dagformer_candidate_a_operator_contract(dagformer_tau=dagformer_tau),
        model=model,
    )
    assert contract is not None
    payload: dict[str, object] = {
        "backend": GRAPH_LEARNING_DAGFORMER,
        "dagformer_tau": dagformer_tau,
        "state_dict": model.state_dict(),
        DAGFORMER_OPERATOR_CONTRACT_FIELD: contract,
        "trainer_config": {
            "dagformer_attention_backend": DAGFORMER_ATTENTION_FACTORIZED,
            "dagformer_random_feature_rank": 30,
            "dagformer_projection_seed": 0,
            "dagformer_numerical_stabilizer": 1e-6,
            "dagformer_tau": dagformer_tau,
            "use_gumbel": False,
            "use_bn": True,
            "resolved_hparams": {
                "dagformer_attention_backend": DAGFORMER_ATTENTION_FACTORIZED,
                "dagformer_random_feature_rank": 30,
                "dagformer_projection_seed": 0,
                "dagformer_numerical_stabilizer": 1e-6,
                "dagformer_tau": dagformer_tau,
                "use_gumbel": False,
                "use_bn": True,
            },
        },
    }
    return payload, model


def _mutate_tau_carrier(
    payload: dict[str, object],
    *,
    location: str,
    mutation: str,
) -> None:
    trainer_config = payload["trainer_config"]
    assert isinstance(trainer_config, dict)
    resolved_hparams = trainer_config["resolved_hparams"]
    assert isinstance(resolved_hparams, dict)
    operator_contract = payload[DAGFORMER_OPERATOR_CONTRACT_FIELD]
    assert isinstance(operator_contract, dict)
    carriers = {
        "artifact": payload,
        "trainer-config": trainer_config,
        "resolved-hparams": resolved_hparams,
        "operator-contract": operator_contract,
    }
    carrier = carriers[location]
    if mutation == "missing":
        carrier.pop("dagformer_tau")
    elif mutation == "null":
        carrier["dagformer_tau"] = None
    elif mutation == "quarter-vs-one":
        carrier["dagformer_tau"] = 0.25
    else:
        raise AssertionError(f"Unhandled mutation {mutation!r}.")


def test_projection_manifest_validator_is_the_only_checkpoint_public_api() -> None:
    assert hasattr(
        line_graph_experiment,
        "validate_dagformer_checkpoint_projection_manifest",
    )
    assert not hasattr(
        line_graph_experiment,
        "validate_dagformer_checkpoint_projection_buffers",
    )
    assert "validate_dagformer_checkpoint_projection_manifest" in (
        line_graph_experiment.__all__
    )


def test_projection_manifest_is_hash_bound_and_wrapper_independent() -> None:
    line_model = _projection_manifest_model(wrapper_name="line_backbone")
    heterograph_model = _projection_manifest_model(wrapper_name="heterograph_backbone")
    line_manifest = dagformer_projection_manifest(line_model)
    heterograph_manifest = dagformer_projection_manifest(heterograph_model)

    validate_dagformer_projection_manifest(line_manifest)
    validate_dagformer_projection_manifest(heterograph_manifest)
    line_contract = bind_dagformer_projection_contract(
        dagformer_candidate_a_operator_contract(dagformer_tau=1.0),
        model=line_model,
    )
    heterograph_contract = bind_dagformer_projection_contract(
        dagformer_candidate_a_operator_contract(dagformer_tau=1.0),
        model=heterograph_model,
    )
    assert line_contract is not None
    assert heterograph_contract is not None
    assert dagformer_projection_manifest_identity(
        line_contract
    ) == dagformer_projection_manifest_identity(heterograph_contract)
    assert line_manifest["bindings"] != heterograph_manifest["bindings"]


def test_projection_contract_binding_rejects_nonpersistent_buffers() -> None:
    model = _projection_manifest_model(
        wrapper_name="backbone",
        persistent=False,
    )

    with pytest.raises(ValueError, match="missing projection buffer"):
        bind_dagformer_projection_contract(
            dagformer_candidate_a_operator_contract(dagformer_tau=1.0),
            model=model,
        )


def test_projection_manifest_rejects_hash_and_tensor_mutation() -> None:
    model = _projection_manifest_model(wrapper_name="backbone")
    contract = bind_dagformer_projection_contract(
        dagformer_candidate_a_operator_contract(dagformer_tau=1.0),
        model=model,
    )
    assert contract is not None
    validate_dagformer_checkpoint_projection_manifest(
        contract,
        state_dict=model.state_dict(),
    )

    tampered_manifest = dict(contract["projection_manifest"])
    tampered_manifest["manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="manifest hash mismatch"):
        validate_dagformer_projection_manifest(tampered_manifest)

    tampered_state = dict(model.state_dict())
    projection_name = next(
        name for name in tampered_state if name.endswith("._mi_factorized_projection")
    )
    tampered_state[projection_name] = tampered_state[projection_name].clone()
    tampered_state[projection_name].view(-1)[0] += 1.0
    with pytest.raises(ValueError, match="buffer contract mismatch"):
        validate_dagformer_checkpoint_projection_manifest(
            contract,
            state_dict=tampered_state,
        )


def test_projection_manifest_uses_canonical_layer_order_not_wrapper_names() -> None:
    model = torch.nn.Module()
    for module_name, layer_index in (("z_layer", 0), ("a_layer", 1)):
        conv = torch.nn.Module()
        conv.register_buffer(
            "_mi_factorized_projection",
            torch.full((30, 3), float(layer_index), dtype=torch.float32),
            persistent=True,
        )
        conv._mi_factorized_layer_index = layer_index
        conv._mi_factorized_projection_base_seed = 0
        conv._mi_factorized_projection_seed = layer_index
        conv._mi_factorized_random_feature_rank = 30
        conv._mi_factorized_head_dimension = 3
        model.add_module(module_name, conv)

    manifest = dagformer_projection_manifest(model)

    assert [entry["key"]["layer_index"] for entry in manifest["buffers"]] == [0, 1]
    assert [binding["name"] for binding in manifest["bindings"]] == [
        "z_layer._mi_factorized_projection",
        "a_layer._mi_factorized_projection",
    ]
    validate_dagformer_projection_manifest(manifest)


def test_projection_manifest_rejects_noncanonical_or_malformed_entries() -> None:
    manifest = dagformer_projection_manifest(
        _projection_manifest_model(wrapper_name="backbone")
    )

    reversed_manifest = deepcopy(manifest)
    reversed_manifest["buffers"].reverse()
    reversed_manifest["bindings"].reverse()
    _rehash_projection_manifest(reversed_manifest)
    with pytest.raises(ValueError, match="layer order"):
        validate_dagformer_projection_manifest(reversed_manifest)

    extra_field_manifest = deepcopy(manifest)
    extra_field_manifest["unexpected"] = "not canonical"
    _rehash_projection_manifest(extra_field_manifest)
    with pytest.raises(ValueError, match="fields are malformed"):
        validate_dagformer_projection_manifest(extra_field_manifest)

    nonhex_digest_manifest = deepcopy(manifest)
    nonhex_digest_manifest["buffers"][0]["sha256"] = "g" * 64
    _rehash_projection_manifest(nonhex_digest_manifest)
    with pytest.raises(ValueError, match="SHA-256 is malformed"):
        validate_dagformer_projection_manifest(nonhex_digest_manifest)

    boolean_binding_manifest = deepcopy(manifest)
    boolean_binding_manifest["bindings"][0]["layer_index"] = True
    with pytest.raises(ValueError, match="binding layer indices"):
        validate_dagformer_projection_manifest(boolean_binding_manifest)

    malformed_binding_manifest = deepcopy(manifest)
    malformed_binding_manifest["bindings"][0]["name"] = "backbone.unbound"
    with pytest.raises(ValueError, match="canonical suffix"):
        validate_dagformer_projection_manifest(malformed_binding_manifest)

    boolean_schema_manifest = deepcopy(manifest)
    boolean_schema_manifest["schema_version"] = True
    _rehash_projection_manifest(boolean_schema_manifest)
    with pytest.raises(ValueError, match="schema version"):
        validate_dagformer_projection_manifest(boolean_schema_manifest)

    fractional_shape_manifest = deepcopy(manifest)
    fractional_shape_manifest["buffers"][0]["shape"][0] = 30.0
    _rehash_projection_manifest(fractional_shape_manifest)
    with pytest.raises(ValueError, match="shape identity mismatch"):
        validate_dagformer_projection_manifest(fractional_shape_manifest)


@pytest.mark.parametrize(
    ("attribute", "invalid_value"),
    [
        pytest.param("_mi_factorized_layer_index", False, id="boolean-layer"),
        pytest.param(
            "_mi_factorized_projection_base_seed",
            0.0,
            id="fractional-base-seed",
        ),
        pytest.param(
            "_mi_factorized_random_feature_rank",
            30.0,
            id="fractional-rank",
        ),
    ],
)
def test_projection_manifest_generation_rejects_lossy_integer_metadata(
    attribute: str,
    invalid_value: object,
) -> None:
    model = _projection_manifest_model(wrapper_name="backbone")
    setattr(model.backbone.convs[0], attribute, invalid_value)

    with pytest.raises(ValueError, match="integer metadata is malformed"):
        dagformer_projection_manifest(model)


def test_projection_manifest_identity_binds_rank_dimension_seed_and_upstream() -> None:
    model = _projection_manifest_model(wrapper_name="backbone")
    contract = bind_dagformer_projection_contract(
        dagformer_candidate_a_operator_contract(dagformer_tau=1.0),
        model=model,
    )
    assert contract is not None
    expected_identity = dagformer_projection_manifest_identity(contract)

    rank_mutation = deepcopy(contract)
    for entry in rank_mutation["projection_manifest"]["buffers"]:
        entry["key"]["random_feature_rank"] = 31
        entry["shape"][0] = 31
    _rehash_projection_manifest(rank_mutation["projection_manifest"])
    with pytest.raises(ValueError, match="contract and projection manifest disagree"):
        dagformer_projection_manifest_identity(rank_mutation)

    base_seed_mutation = deepcopy(contract)
    for entry in base_seed_mutation["projection_manifest"]["buffers"]:
        entry["key"]["projection_base_seed"] = 1
        entry["key"]["projection_seed"] = entry["key"]["layer_index"] + 1
    _rehash_projection_manifest(base_seed_mutation["projection_manifest"])
    with pytest.raises(ValueError, match="contract and projection manifest disagree"):
        dagformer_projection_manifest_identity(base_seed_mutation)

    head_dimension_mutation = deepcopy(contract)
    for entry in head_dimension_mutation["projection_manifest"]["buffers"]:
        entry["key"]["head_dimension"] = 4
        entry["shape"][1] = 4
    _rehash_projection_manifest(head_dimension_mutation["projection_manifest"])
    with pytest.raises(ValueError, match="projection identity mismatch"):
        require_dagformer_projection_identity(
            head_dimension_mutation,
            expected_identity,
        )
    with pytest.raises(ValueError, match="shape disagrees"):
        validate_dagformer_checkpoint_projection_manifest(
            head_dimension_mutation,
            state_dict=model.state_dict(),
        )

    upstream_mutation = deepcopy(contract)
    upstream_mutation["projection_manifest"]["upstream_commit"] = "0" * 40
    _rehash_projection_manifest(upstream_mutation["projection_manifest"])
    with pytest.raises(ValueError, match="upstream commit mismatch"):
        dagformer_projection_manifest_identity(upstream_mutation)

    layer_seed_mutation = deepcopy(contract)
    layer_seed_mutation["projection_manifest"]["buffers"][1]["key"][
        "projection_seed"
    ] += 1
    _rehash_projection_manifest(layer_seed_mutation["projection_manifest"])
    with pytest.raises(ValueError, match="seed policy mismatch"):
        dagformer_projection_manifest_identity(layer_seed_mutation)

    string_rank_mutation = deepcopy(contract)
    string_rank_mutation["random_feature_rank"] = "30"
    with pytest.raises(ValueError, match="must be integers"):
        dagformer_projection_manifest_identity(string_rank_mutation)


@pytest.mark.parametrize(
    ("location", "mutation"),
    [
        pytest.param(location, mutation, id=f"{location}-{mutation}")
        for location in (
            "artifact",
            "trainer-config",
            "resolved-hparams",
            "operator-contract",
        )
        for mutation in ("missing", "null", "quarter-vs-one")
    ],
)
def test_factorized_operator_compatibility_requires_every_tau_carrier(
    location: str,
    mutation: str,
) -> None:
    payload, _ = _factorized_identity_payload(dagformer_tau=1.0)
    assert dagformer_operator_contract_is_compatible(
        payload,
        backend=GRAPH_LEARNING_DAGFORMER,
    )
    _mutate_tau_carrier(payload, location=location, mutation=mutation)
    assert not dagformer_operator_contract_is_compatible(
        payload,
        backend=GRAPH_LEARNING_DAGFORMER,
    )
    with pytest.raises(ValueError):
        require_factorized_checkpoint_dagformer_tau(payload)


def test_factorized_operator_compatibility_rejects_tau_mutation() -> None:
    payload, _ = _factorized_identity_payload(dagformer_tau=1.0)
    payload["dagformer_tau"] = 0.25

    assert not dagformer_operator_contract_is_compatible(
        payload,
        backend=GRAPH_LEARNING_DAGFORMER,
    )


def test_factorized_operator_compatibility_rejects_unbound_projection_contract() -> None:
    payload, _ = _factorized_identity_payload()
    payload[DAGFORMER_OPERATOR_CONTRACT_FIELD] = (
        dagformer_candidate_a_operator_contract(dagformer_tau=1.0)
    )

    assert not dagformer_operator_contract_is_compatible(
        payload,
        backend=GRAPH_LEARNING_DAGFORMER,
    )


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        pytest.param("dagformer_random_feature_rank", 30.5, id="fractional-rank"),
        pytest.param("dagformer_projection_seed", 0.5, id="fractional-seed"),
        pytest.param(
            "dagformer_numerical_stabilizer",
            "1e-6",
            id="string-stabilizer",
        ),
        pytest.param("use_gumbel", 0, id="integer-use-gumbel"),
        pytest.param("use_bn", 1, id="integer-use-bn"),
    ],
)
def test_factorized_operator_compatibility_rejects_lossy_hparam_coercions(
    field_name: str,
    invalid_value: object,
) -> None:
    payload, _ = _factorized_identity_payload()
    trainer_config = payload["trainer_config"]
    assert isinstance(trainer_config, dict)
    resolved_hparams = trainer_config["resolved_hparams"]
    assert isinstance(resolved_hparams, dict)
    resolved_hparams[field_name] = invalid_value

    assert not dagformer_operator_contract_is_compatible(
        payload,
        backend=GRAPH_LEARNING_DAGFORMER,
    )


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        pytest.param("version", True, id="boolean-contract-version"),
        pytest.param("mask_plan_version", True, id="boolean-mask-version"),
        pytest.param("rb_order", False, id="boolean-rb-order"),
        pytest.param("sat", False, id="boolean-sat"),
        pytest.param("use_gumbel", 0, id="integer-use-gumbel"),
        pytest.param("use_bn", 1, id="integer-use-bn"),
    ],
)
def test_factorized_operator_identity_rejects_bool_integer_equivalence(
    field_name: str,
    invalid_value: object,
) -> None:
    payload, _ = _factorized_identity_payload()
    contract = payload[DAGFORMER_OPERATOR_CONTRACT_FIELD]
    assert isinstance(contract, dict)
    contract[field_name] = invalid_value

    assert not dagformer_operator_contract_is_compatible(
        payload,
        backend=GRAPH_LEARNING_DAGFORMER,
    )
    with pytest.raises(ValueError, match="does not match Candidate A"):
        require_factorized_operator_launch_ready(
            dagformer_tau=payload["dagformer_tau"],
            operator_contract=contract,
            state_dict=payload["state_dict"],
        )


def test_tau_carrier_api_rejects_quarter_vs_one_mutation() -> None:
    with pytest.raises(ValueError, match="disagree"):
        require_matching_dagformer_tau_carriers(
            {"manifest-row": 0.25, "checkpoint": 1.0}
        )


def test_factorized_operator_identity_api_accepts_canonical_temperature() -> None:
    payload, _ = _factorized_identity_payload(dagformer_tau=1.0)
    contract = payload[DAGFORMER_OPERATOR_CONTRACT_FIELD]
    assert isinstance(contract, dict)

    require_factorized_operator_launch_ready(
        dagformer_tau=1.0,
        operator_contract=contract,
        state_dict=payload["state_dict"],
    )


def _factorized_serialization_setup(
    *,
    dagformer_tau: float = 1.0,
    hidden_dim: int = 8,
    num_layers: int = 1,
    num_heads: int = 1,
    alignment_input_dim: int = 6,
) -> tuple[LineGraphBackendSetup, ModularPipelineSelection]:
    selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
    )
    setup = _build_line_graph_backend(
        GRAPH_LEARNING_DAGFORMER,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout=0.0,
        use_bn=True,
        use_gumbel=False,
        top_k=None,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        alignment_input_dim=alignment_input_dim,
        complete_dag_eval_contexts_per_batch=3,
        modular_selection=selection,
        dagformer_attention_backend=DAGFORMER_ATTENTION_FACTORIZED,
        dagformer_tau=dagformer_tau,
    )
    return setup, selection


def _factorized_serialization_result() -> LineGraphTrainResult:
    return LineGraphTrainResult(
        losses=[1.0],
        train_history=[],
        validation_history=[],
        best_step=1,
        best_metric=0.5,
        best_metrics={"auroc": 0.5},
        final_loss=1.0,
        final_metrics={"auroc": 0.5},
    )


def _save_factorized_identity_checkpoint(
    tmp_path: Path,
    *,
    dagformer_tau: float = 1.0,
    hidden_dim: int = 8,
    num_layers: int = 1,
    num_heads: int = 1,
    alignment_input_dim: int = 6,
) -> tuple[LineGraphBackendSetup, ModularPipelineSelection, object]:
    setup, selection = _factorized_serialization_setup(
        dagformer_tau=dagformer_tau,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        alignment_input_dim=alignment_input_dim,
    )
    artifacts = save_line_graph_run(
        tmp_path,
        setup=setup,
        result=_factorized_serialization_result(),
        case_ids=["3"],
        trainer_args={
            "resolved_hparams": {
                "hidden_dim": hidden_dim,
                "num_layers": num_layers,
                "num_heads": num_heads,
                "dropout": 0.0,
                "use_bn": True,
                "use_gumbel": False,
                "complete_dag_eval_contexts_per_batch": 3,
            }
        },
        checkpoint_policy=CHECKPOINT_POLICY_BEST,
    )
    return setup, selection, artifacts


def test_factorized_save_binds_all_tau_and_projection_identity_carriers(
    tmp_path: Path,
) -> None:
    setup, selection, artifacts = _save_factorized_identity_checkpoint(tmp_path)
    checkpoint_path = tmp_path / setup.checkpoint_name
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    trainer_config = checkpoint["trainer_config"]
    resolved_hparams = trainer_config["resolved_hparams"]
    contract = checkpoint[DAGFORMER_OPERATOR_CONTRACT_FIELD]

    assert checkpoint["dagformer_tau"] == 1.0
    assert trainer_config["dagformer_tau"] == 1.0
    assert resolved_hparams["dagformer_tau"] == 1.0
    assert contract["dagformer_tau"] == 1.0
    assert require_factorized_checkpoint_dagformer_tau(checkpoint) == 1.0
    assert dagformer_projection_manifest_identity(contract)["manifest_sha256"]

    metrics_path = tmp_path / setup.metrics_name
    metrics = json.loads(metrics_path.read_text())
    assert require_factorized_checkpoint_dagformer_tau(metrics) == 1.0
    assert line_graph_metrics_artifact_matches(
        metrics_path,
        backend=GRAPH_LEARNING_DAGFORMER,
        case_ids=["3"],
        modular_selection=selection.to_dict(),
        feature_alignment_spec=setup.feature_alignment_spec.to_dict(),
        expected_dagformer_operator_contract=contract,
    )

    summary_path = tmp_path / "factorized-summary.json"
    write_comparison_summary(
        summary_path,
        benchmark="interpbench",
        case_ids=["3"],
        runs=[artifacts],
    )
    assert summary_path.exists()

    _, loaded_setup = load_line_graph_backend_setup_from_checkpoint(
        checkpoint_path,
        device="cpu",
    )
    assert loaded_setup.dagformer_tau == 1.0
    graph_learner = loaded_setup.model.graph_learner
    assert graph_learner.config.complete_dag_eval_contexts_per_batch == 3


def test_factorized_save_accepts_canonical_operator(tmp_path: Path) -> None:
    setup, _ = _factorized_serialization_setup(dagformer_tau=1.0)
    output_dir = tmp_path / "factorized-output"

    save_line_graph_run(
        output_dir,
        setup=setup,
        result=_factorized_serialization_result(),
        case_ids=["3"],
        trainer_args={},
        checkpoint_policy=CHECKPOINT_POLICY_BEST,
    )
    assert output_dir.exists()


def test_manual_dagformer_setup_cannot_bypass_missing_operator_contract() -> None:
    setup, _ = _factorized_serialization_setup()
    unbound_setup = replace(setup, dagformer_operator_contract=None)

    with pytest.raises(ValueError, match="missing its operator contract"):
        create_line_graph_trainer(
            unbound_setup,
            device="cpu",
            max_steps=1,
            learning_rate=1e-3,
            weight_decay=0.0,
            cases_per_step=1,
            eval_every_steps=0,
            patience_evals=0,
        )


@pytest.mark.parametrize(
    ("location", "mutation"),
    [
        pytest.param("artifact", "missing", id="missing-artifact"),
        pytest.param("trainer-config", "null", id="null-trainer-config"),
        pytest.param(
            "resolved-hparams",
            "quarter-vs-one",
            id="mutated-resolved-hparams",
        ),
        pytest.param(
            "operator-contract",
            "quarter-vs-one",
            id="mutated-operator-contract",
        ),
    ],
)
def test_factorized_checkpoint_reload_rejects_tau_carrier_mutation(
    tmp_path: Path,
    location: str,
    mutation: str,
) -> None:
    setup, _, _ = _save_factorized_identity_checkpoint(tmp_path)
    checkpoint_path = tmp_path / setup.checkpoint_name
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    _mutate_tau_carrier(checkpoint, location=location, mutation=mutation)
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ValueError):
        load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )


def test_factorized_checkpoint_reload_rejects_projection_buffer_mutation(
    tmp_path: Path,
) -> None:
    setup, _, _ = _save_factorized_identity_checkpoint(tmp_path)
    checkpoint_path = tmp_path / setup.checkpoint_name
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    projection_name = next(
        name
        for name in checkpoint["state_dict"]
        if name.endswith("._mi_factorized_projection")
    )
    checkpoint["state_dict"][projection_name] = checkpoint["state_dict"][
        projection_name
    ].clone()
    checkpoint["state_dict"][projection_name].view(-1)[0] += 1.0
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ValueError, match="buffer contract mismatch"):
        load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )


def test_factorized_checkpoint_reload_accepts_fresh_projection_variation(
    tmp_path: Path,
) -> None:
    setup, _, _ = _save_factorized_identity_checkpoint(tmp_path)
    checkpoint_path = tmp_path / setup.checkpoint_name
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    original_build = line_graph_experiment.build_line_graph_backend

    def build_with_distinct_projection(*args, **kwargs):
        reconstructed = original_build(*args, **kwargs)
        contract = reconstructed.dagformer_operator_contract
        if not isinstance(contract, dict):
            return reconstructed
        projection_name = next(
            name
            for name in reconstructed.model.state_dict()
            if name.endswith("._mi_factorized_projection")
        )
        with torch.no_grad():
            reconstructed.model.state_dict()[projection_name].view(-1)[0] += 1.0
        rebound_contract = bind_dagformer_projection_contract(
            contract,
            model=reconstructed.model,
        )
        return replace(
            reconstructed,
            dagformer_operator_contract=rebound_contract,
        )

    with patch.object(
        line_graph_experiment,
        "build_line_graph_backend",
        side_effect=build_with_distinct_projection,
    ):
        loaded_checkpoint, loaded_setup = (
            load_line_graph_backend_setup_from_checkpoint(
                checkpoint_path,
                device="cpu",
            )
        )

    assert loaded_setup.dagformer_operator_contract == checkpoint[
        DAGFORMER_OPERATOR_CONTRACT_FIELD
    ]
    assert set(loaded_setup.model.state_dict()) == set(loaded_checkpoint["state_dict"])
    assert all(
        torch.equal(
            loaded_setup.model.state_dict()[name],
            loaded_checkpoint["state_dict"][name],
        )
        for name in loaded_checkpoint["state_dict"]
    )


def test_factorized_checkpoint_reload_rejects_stable_reconstruction_drift(
    tmp_path: Path,
) -> None:
    setup, _, _ = _save_factorized_identity_checkpoint(tmp_path)
    checkpoint_path = tmp_path / setup.checkpoint_name
    original_build = line_graph_experiment.build_line_graph_backend

    def build_with_stable_drift(*args, **kwargs):
        reconstructed = original_build(*args, **kwargs)
        contract = reconstructed.dagformer_operator_contract
        if not isinstance(contract, dict):
            return reconstructed
        drifted_contract = dict(contract)
        drifted_contract["numerical_stabilizer"] = 2e-6
        return replace(
            reconstructed,
            dagformer_operator_contract=drifted_contract,
        )

    with patch.object(
        line_graph_experiment,
        "build_line_graph_backend",
        side_effect=build_with_stable_drift,
    ):
        with pytest.raises(
            ValueError,
            match="does not match the reconstructed backend",
        ):
            load_line_graph_backend_setup_from_checkpoint(
                checkpoint_path,
                device="cpu",
            )


def test_factorized_checkpoint_reload_rejects_projection_contract_mutation(
    tmp_path: Path,
) -> None:
    setup, _, _ = _save_factorized_identity_checkpoint(tmp_path)
    checkpoint_path = tmp_path / setup.checkpoint_name
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    projection_manifest = checkpoint[DAGFORMER_OPERATOR_CONTRACT_FIELD][
        "projection_manifest"
    ]
    projection_manifest["buffers"][0]["sha256"] = "0" * 64
    _rehash_projection_manifest(projection_manifest)
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ValueError, match="buffer contract mismatch"):
        load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )


@pytest.mark.parametrize(
    ("hidden_dim", "num_layers", "num_heads"),
    [
        pytest.param(64, 2, 8, id="runtime-two-layer"),
        pytest.param(64, 3, 4, id="qwen-shaped-three-layer"),
    ],
)
def test_factorized_checkpoint_reload_uses_serialized_projection_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hidden_dim: int,
    num_layers: int,
    num_heads: int,
) -> None:
    setup, _, _ = _save_factorized_identity_checkpoint(
        tmp_path,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        alignment_input_dim=96,
    )
    checkpoint_path = tmp_path / setup.checkpoint_name
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    resolved_hparams = checkpoint["trainer_config"]["resolved_hparams"]
    assert resolved_hparams["hidden_dim"] == hidden_dim
    assert resolved_hparams["num_layers"] == num_layers
    assert resolved_hparams["num_heads"] == num_heads
    serialized_contract = deepcopy(
        checkpoint[DAGFORMER_OPERATOR_CONTRACT_FIELD]
    )

    def build_with_different_realized_projection(
        *args: object,
        **kwargs: object,
    ) -> LineGraphBackendSetup:
        rebuilt = _build_line_graph_backend(*args, **kwargs)
        projection = next(
            buffer
            for name, buffer in rebuilt.model.named_buffers()
            if name.endswith("._mi_factorized_projection")
        )
        with torch.no_grad():
            projection.view(-1)[0] += 1.0
        rebound_contract = bind_dagformer_projection_contract(
            rebuilt.dagformer_operator_contract,
            model=rebuilt.model,
        )
        assert rebound_contract != serialized_contract
        return replace(
            rebuilt,
            dagformer_operator_contract=rebound_contract,
        )

    monkeypatch.setattr(
        line_graph_experiment,
        "build_line_graph_backend",
        build_with_different_realized_projection,
    )

    loaded_checkpoint, loaded_setup = (
        load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )
    )

    assert loaded_setup.dagformer_operator_contract == serialized_contract
    validate_dagformer_checkpoint_projection_manifest(
        serialized_contract,
        state_dict=loaded_setup.model.state_dict(),
    )
    assert (
        loaded_checkpoint[DAGFORMER_OPERATOR_CONTRACT_FIELD]
        == serialized_contract
    )


def test_factorized_checkpoint_reload_rejects_fractional_candidate_hparam(
    tmp_path: Path,
) -> None:
    setup, _, _ = _save_factorized_identity_checkpoint(tmp_path)
    checkpoint_path = tmp_path / setup.checkpoint_name
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    checkpoint["trainer_config"]["resolved_hparams"][
        "dagformer_random_feature_rank"
    ] = 30.5
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ValueError, match="exact integer"):
        load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        pytest.param("mask_plan_version", True, id="boolean-mask-version"),
        pytest.param("rb_order", False, id="boolean-rb-order"),
        pytest.param("use_gumbel", 0, id="integer-use-gumbel"),
    ],
)
def test_factorized_checkpoint_reload_rejects_bool_integer_contract_mutation(
    tmp_path: Path,
    field_name: str,
    invalid_value: object,
) -> None:
    setup, _, _ = _save_factorized_identity_checkpoint(tmp_path)
    checkpoint_path = tmp_path / setup.checkpoint_name
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    checkpoint[DAGFORMER_OPERATOR_CONTRACT_FIELD][field_name] = invalid_value
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ValueError, match="disagrees with trainer_config"):
        load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )


def _mib_localization_identity(task_id: str) -> MIBLocalizationIdentity:
    evaluator = official_mib_source_identity()
    return MIBLocalizationIdentity(
        task_id=task_id,
        source_commit="a" * 40,
        source_tree="b" * 40,
        mib_gitlink=evaluator["mib_fork_commit"],
        model_id=task_id.rsplit("_", maxsplit=1)[0],
        model_revision="c" * 40,
        tokenizer_id=task_id.rsplit("_", maxsplit=1)[0],
        tokenizer_revision="d" * 40,
        evaluator_identity=tuple(sorted(evaluator.items())),
        public_test_fingerprint="filtered-public-test-fingerprint",
        public_test_total_count=100,
        public_test_order=MIB_LOCALIZATION_PUBLIC_TEST_ORDER,
        prefix_rule=MIB_LOCALIZATION_PREFIX_RULE,
        realized_count=100,
    )


def _mib_localization_metadata(task_id: str) -> dict[str, object]:
    return {
        MIB_LOCALIZATION_IDENTITY_METADATA_FIELD: (
            _mib_localization_identity(task_id).to_metadata()
        )
    }


def _feature_attention_slot_count(
    feature_creation: str,
    graph_transformation: str = GRAPH_TRANSFORMATION_LINE_DIGRAPH,
) -> int:
    if feature_creation == FEATURE_CREATION_RAW:
        if graph_transformation == GRAPH_TRANSFORMATION_COMPONENT_GRAPH:
            return 3
        return 6
    raise AssertionError(f"Unexpected feature_creation={feature_creation!r}.")


def _feature_attention_input_dim(
    feature_creation: str,
    graph_transformation: str = GRAPH_TRANSFORMATION_LINE_DIGRAPH,
    *,
    role_dim: int = 2,
) -> int:
    return int(role_dim) * _feature_attention_slot_count(
        feature_creation,
        graph_transformation,
    )


def _component_graph_selection(
    graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED,
) -> ModularPipelineSelection:
    return ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=GRAPH_TRANSFORMATION_COMPONENT_GRAPH,
        graph_learning=GRAPH_LEARNING_DIRGNN,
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
    complete_dag_eval_contexts_per_batch: int = 0,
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
        complete_dag_eval_contexts_per_batch=(
            complete_dag_eval_contexts_per_batch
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
            selection.graph_transformation,
        ),
        modular_selection=selection,
    )


def test_build_line_graph_backend_requires_explicit_modular_selection():
    with pytest.raises(ValueError, match="explicit six-axis modular_selection"):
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
            graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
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
    graph_transformation: str = GRAPH_TRANSFORMATION_LINE_DIGRAPH,
    graph_learning: str = GRAPH_LEARNING_DAGFORMER,
    graph_connectivity: str = GRAPH_CONNECTIVITY_OBSERVED,
) -> ModularPipelineSelection:
    return ModularPipelineSelection(
        feature_creation=feature_creation,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=graph_transformation,
        graph_learning=graph_learning,
        graph_connectivity=graph_connectivity,
    )


def test_factorized_backend_requires_explicit_dagformer_tau() -> None:
    selection = _feature_attention_selection(feature_creation=FEATURE_CREATION_RAW)
    with pytest.raises(ValueError, match="dagformer_tau must be explicit"):
        _build_line_graph_backend(
            GRAPH_LEARNING_DAGFORMER,
            hidden_dim=8,
            num_layers=1,
            num_heads=2,
            dropout=0.0,
            use_bn=True,
            use_gumbel=False,
            top_k=None,
            feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            alignment_input_dim=6,
            modular_selection=selection,
            dagformer_attention_backend=DAGFORMER_ATTENTION_FACTORIZED,
        )


@pytest.mark.parametrize(
    "graph_transformation",
    [
        pytest.param(GRAPH_TRANSFORMATION_LINE_DIGRAPH, id="line"),
        pytest.param(GRAPH_TRANSFORMATION_HETEROGRAPH, id="heterograph"),
    ],
)
@pytest.mark.parametrize(
    "graph_connectivity",
    [
        pytest.param(GRAPH_CONNECTIVITY_OBSERVED, id="observed"),
        pytest.param(GRAPH_CONNECTIVITY_NO_EDGES, id="no-edges"),
        pytest.param(GRAPH_CONNECTIVITY_COMPLETE_DAG, id="complete-dag"),
    ],
)
def test_factorized_backend_constructs_each_approved_raw_topology_arm(
    graph_transformation: str,
    graph_connectivity: str,
) -> None:
    selection = _feature_attention_selection(
        feature_creation=FEATURE_CREATION_RAW,
        graph_transformation=graph_transformation,
        graph_connectivity=graph_connectivity,
    )
    setup = _build_line_graph_backend(
        GRAPH_LEARNING_DAGFORMER,
        hidden_dim=8,
        num_layers=1,
        num_heads=2,
        dropout=0.0,
        use_bn=True,
        use_gumbel=False,
        top_k=None,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        alignment_input_dim=_feature_attention_input_dim(
            FEATURE_CREATION_RAW,
            graph_transformation,
        ),
        complete_dag_eval_contexts_per_batch=3,
        modular_selection=selection,
        dagformer_attention_backend=DAGFORMER_ATTENTION_FACTORIZED,
        dagformer_tau=1.0,
    )

    assert setup.modular_selection == selection
    assert setup.graph_connectivity == graph_connectivity
    assert setup.materialize_complete_dag is False
    assert setup.dagformer_tau == 1.0
    assert setup.dagformer_operator_contract is not None
    assert (
        setup.dagformer_operator_contract["attention_backend"]
        == DAGFORMER_ATTENTION_FACTORIZED
    )
    validate_dagformer_projection_manifest(
        setup.dagformer_operator_contract["projection_manifest"]
    )
    graph_learner = setup.model.graph_learner
    dagformer_config = (
        graph_learner.backbone.config
        if isinstance(graph_learner, StructuralHeterographDAGformerClassifier)
        else graph_learner.config
    )
    assert dagformer_config.complete_dag_eval_contexts_per_batch == 3
    assert setup.run_label.endswith("-factorized")


def test_factorized_complete_dag_backend_is_launch_ready_after_build() -> None:
    selection = _feature_attention_selection(
        feature_creation=FEATURE_CREATION_RAW,
        graph_transformation=GRAPH_TRANSFORMATION_HETEROGRAPH,
        graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
    )
    setup = _build_line_graph_backend(
        GRAPH_LEARNING_DAGFORMER,
        hidden_dim=8,
        num_layers=1,
        num_heads=2,
        dropout=0.0,
        use_bn=True,
        use_gumbel=False,
        top_k=None,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        alignment_input_dim=_feature_attention_input_dim(
            FEATURE_CREATION_RAW,
            GRAPH_TRANSFORMATION_HETEROGRAPH,
        ),
        modular_selection=selection,
        dagformer_attention_backend=DAGFORMER_ATTENTION_FACTORIZED,
        dagformer_tau=1.0,
    )

    contract = setup.dagformer_operator_contract
    assert contract is not None
    assert contract["launch_ready"] is True
    require_factorized_operator_launch_ready(
        dagformer_tau=setup.dagformer_tau,
        operator_contract=contract,
        state_dict=setup.model.state_dict(),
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
            GRAPH_TRANSFORMATION_COMPONENT_GRAPH,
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
        input_dim=6,
        feature_creation=FEATURE_CREATION_RAW,
        role_dim=2,
        role_slot_count=3,
        component_node_roles=True,
    )
    assert (
        setup.feature_metadata.dynamic_payload_format
        == GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT
    )
    assert current_component_edge_pipeline_contract(selection)[
        "component_edge_readout"
    ] == "ordered_component_node_endpoint_readout"
    expected_suffix = (
        "_no_edges"
        if graph_connectivity == GRAPH_CONNECTIVITY_NO_EDGES
        else ""
    )
    assert setup.run_label == (
        f"dirgnn_raw_feature_attention_component_graph{expected_suffix}"
    )
    assert setup.checkpoint_name == (
        "line_graph_dirgnn_raw_feature_attention_component_graph"
        f"{expected_suffix}.pt"
    )


def test_build_line_graph_backend_constructs_every_dirgnn_hpo_cell():
    dirgnn_entries = [
        entry
        for entry in LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES
        if entry.modular_selection.graph_learning == GRAPH_LEARNING_DIRGNN
    ]

    assert len(dirgnn_entries) == 4
    for entry in dirgnn_entries:
        setup = _build_backend_for_selection(entry.modular_selection)

        assert setup.backend == GRAPH_LEARNING_DIRGNN
        assert setup.modular_selection == entry.modular_selection
        if entry.modular_selection.graph_transformation == GRAPH_TRANSFORMATION_LINE_DIGRAPH:
            assert isinstance(setup.model, FeatureAttentionLineGraphClassifier)
            assert isinstance(setup.model.graph_learner, DirGNNLineGraphClassifier)
        else:
            assert isinstance(setup.model, FeatureAttentionHeterographClassifier)
            assert isinstance(
                setup.model.graph_learner,
                StructuralHeterographDirGNNClassifier,
            )


def test_component_evaluation_context_budget_covers_complete_dirgnn_inventory():
    component_entries = [
        entry
        for entry in LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES
        if entry.modular_selection.graph_learning == GRAPH_LEARNING_DIRGNN
    ]

    assert len(component_entries) == 4
    for entry in component_entries:
        setup = _build_backend_for_selection(entry.modular_selection)
        graph_learner = getattr(setup.model, "graph_learner", setup.model)
        config_before = deepcopy(graph_learner.config)
        state_keys_before = tuple(setup.model.state_dict())

        assert configure_component_evaluation_context_edge_budget(
            setup,
            max_context_edges_per_batch=123,
        ) == 123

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
            for entry in LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES
            if entry.modular_selection.graph_learning == GRAPH_LEARNING_DIRGNN
        )
    )
    expected_error = TypeError if invalid is True else ValueError
    with pytest.raises(expected_error, match="must be an integer|must be positive"):
        configure_component_evaluation_context_edge_budget(
            setup,
            max_context_edges_per_batch=invalid,
        )


def test_component_graph_evaluation_context_budget_has_topology_local_setter() -> None:
    setup = _build_backend_for_selection(_component_graph_selection())
    line_setup = _build_backend_for_selection(
        ModularPipelineSelection(
            feature_creation=FEATURE_CREATION_RAW,
            feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
            graph_learning=GRAPH_LEARNING_DIRGNN,
            graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
        )
    )
    graph_learner = setup.model.graph_learner
    config_before = deepcopy(graph_learner.config)
    state_keys_before = tuple(setup.model.state_dict())

    with pytest.raises(TypeError, match="component DirGNN setups"):
        configure_component_evaluation_context_edge_budget(
            setup,
            max_context_edges_per_batch=123,
        )
    with pytest.raises(TypeError, match="component DirGNN setups"):
        configure_component_evaluation_context_edge_budget(
            replace(setup, model=graph_learner),
            max_context_edges_per_batch=123,
        )
    with pytest.raises(TypeError, match="component DirGNN setups"):
        configure_component_evaluation_context_edge_budget(
            replace(line_setup, modular_selection=setup.modular_selection),
            max_context_edges_per_batch=123,
        )
    assert configure_component_graph_evaluation_context_edge_budget(
        setup,
        max_context_edges_per_batch=123,
    ) == 123

    assert graph_learner._evaluation_max_context_edges_per_batch == 123
    assert graph_learner.config == config_before
    assert tuple(setup.model.state_dict()) == state_keys_before


@pytest.mark.parametrize("invalid", [True, 0, -1])
def test_component_graph_evaluation_context_budget_rejects_invalid_values(
    invalid: object,
) -> None:
    setup = _build_backend_for_selection(_component_graph_selection())
    expected_error = TypeError if invalid is True else ValueError
    with pytest.raises(expected_error, match="must be an integer|must be positive"):
        configure_component_graph_evaluation_context_edge_budget(
            setup,
            max_context_edges_per_batch=invalid,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "selection",
    (
        ModularPipelineSelection(
            feature_creation=FEATURE_CREATION_RAW,
            feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
            graph_learning=GRAPH_LEARNING_DIRGNN,
            graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
        ),
        ModularPipelineSelection(
            feature_creation=FEATURE_CREATION_RAW,
            feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            graph_transformation=GRAPH_TRANSFORMATION_HETEROGRAPH,
            graph_learning=GRAPH_LEARNING_DIRGNN,
            graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
        ),
    ),
)
def test_component_graph_evaluation_context_budget_rejects_other_topologies(
    selection: ModularPipelineSelection,
) -> None:
    with pytest.raises(TypeError, match="only to component_graph DirGNN"):
        configure_component_graph_evaluation_context_edge_budget(
            _build_backend_for_selection(selection),
            max_context_edges_per_batch=123,
        )


def test_component_graph_evaluation_context_budget_options_preserve_caller_order() -> None:
    assert component_graph_evaluation_context_edge_budget_options(()) == ()
    assert component_graph_evaluation_context_edge_budget_options(
        (8_192, 2_048, 4_096),
    ) == (8_192, 2_048, 4_096)


@pytest.mark.parametrize(
    ("options", "error_type", "message"),
    (
        ((True,), TypeError, "must be integers"),
        ((0,), ValueError, "must be positive"),
        ((2_048, 2_048), ValueError, "must be distinct"),
    ),
)
def test_component_graph_evaluation_context_edge_budget_options_reject_invalid_declarations(
    options: tuple[object, ...],
    error_type: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error_type, match=message):
        component_graph_evaluation_context_edge_budget_options(options)  # type: ignore[arg-type]


def _save_dirgnn_component_checkpoint(
    tmp_path,
    *,
    hidden_dim=8,
    dirgnn_convolution="graphconv",
):
    selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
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
    result = LineGraphTrainResult(
        losses=[1.0],
        train_history=[],
        validation_history=[],
        best_step=1,
        best_metric=0.3,
        final_loss=1.0,
        best_metrics={"auroc": 0.3},
        final_metrics={"auroc": 0.3},
    )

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
                "alignment_input_dim": _feature_attention_input_dim(FEATURE_CREATION_RAW),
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
    assert artifacts.dirgnn_operator_contract == (
        checkpoint_payload[DIRGNN_OPERATOR_CONTRACT_FIELD]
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
        match=f"pipeline contract mismatch for {field_name!r}",
    ):
        load_line_graph_backend_setup_from_checkpoint(checkpoint_path, device="cpu")

    metrics_path = tmp_path / setup.metrics_name
    metrics_payload = json.loads(metrics_path.read_text())
    metrics_payload[COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD][field_name] = (
        invalid_value
    )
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
    assert setup.checkpoint_name == "line_graph_dirgnn_raw_feature_attention_no_edges.pt"
    assert checkpoint_payload["backend"] == GRAPH_LEARNING_DIRGNN
    assert checkpoint_payload["modular_selection"]["graph_learning"] == GRAPH_LEARNING_DIRGNN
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
    assert artifacts.dirgnn_operator_contract == (
        checkpoint_payload[DIRGNN_OPERATOR_CONTRACT_FIELD]
    )
    assert loaded_setup.backend == GRAPH_LEARNING_DIRGNN
    assert loaded_setup.modular_selection == selection
    assert isinstance(loaded_setup.model, FeatureAttentionLineGraphClassifier)
    assert isinstance(loaded_setup.model.graph_learner, DirGNNLineGraphClassifier)

    metrics_payload = json.loads((tmp_path / setup.metrics_name).read_text())
    assert metrics_payload[DIRGNN_OPERATOR_CONTRACT_FIELD] == (
        checkpoint_payload[DIRGNN_OPERATOR_CONTRACT_FIELD]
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
        match=f"operator contract mismatch for {field_name!r}",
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

    with pytest.raises(ValueError, match="operator contract has the wrong field set") as error:
        load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )

    assert f"missing={expected_missing}" in str(error.value)
    assert f"unexpected={expected_unexpected}" in str(error.value)


def test_dirgnn_checkpoint_rejects_unversioned_and_legacy_contracts(tmp_path):
    checkpoint_path = tmp_path / "dirgnn.pt"
    base_payload = {
        "backend": GRAPH_LEARNING_DIRGNN,
        "state_dict": {},
    }
    torch.save(base_payload, checkpoint_path)

    with pytest.raises(ValueError, match="Unversioned DirGNN checkpoint"):
        load_line_graph_backend_setup_from_checkpoint(checkpoint_path, device="cpu")

    legacy_payload = dict(base_payload)
    legacy_payload["model_implementation_version"] = 2
    torch.save(legacy_payload, checkpoint_path)
    with pytest.raises(
        ValueError,
        match="Legacy DirGNN checkpoint model_implementation_version 2",
    ):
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
    metrics_payload[DIRGNN_OPERATOR_CONTRACT_FIELD] = (
        current_dirgnn_operator_contract()
    )
    metrics_payload[DIRGNN_OPERATOR_CONTRACT_FIELD]["aggregation"] = "mean"
    metrics_path.write_text(json.dumps(metrics_payload) + "\n")
    assert not line_graph_metrics_artifact_matches(metrics_path, **match_kwargs)


def test_dirgnn_structural_heterograph_checkpoint_metadata_roundtrips(tmp_path):
    selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=GRAPH_TRANSFORMATION_HETEROGRAPH,
        graph_learning=GRAPH_LEARNING_DIRGNN,
        graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
    )
    alignment_input_dim = _feature_attention_input_dim(
        FEATURE_CREATION_RAW,
        GRAPH_TRANSFORMATION_HETEROGRAPH,
    )
    setup = build_line_graph_backend(
        GRAPH_LEARNING_DIRGNN,
        hidden_dim=16,
        num_layers=1,
        num_heads=1,
        dropout=0.0,
        top_k=None,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        alignment_input_dim=alignment_input_dim,
        modular_selection=selection,
    )
    result = LineGraphTrainResult(
        losses=[1.0],
        train_history=[],
        validation_history=[],
        best_step=1,
        best_metric=0.3,
        final_loss=1.0,
        best_metrics={"auroc": 0.3},
        final_metrics={"auroc": 0.3},
    )

    save_line_graph_run(
        tmp_path,
        setup=setup,
        result=result,
        case_ids=["3"],
        trainer_args={
            "resolved_hparams": {
                "hidden_dim": 16,
                "num_layers": 1,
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

    assert setup.run_label == (
        "dirgnn_raw_feature_attention_structural_heterograph_no_edges"
    )
    assert setup.checkpoint_name == (
        "line_graph_dirgnn_raw_feature_attention_structural_heterograph_no_edges.pt"
    )
    assert checkpoint_payload["backend"] == GRAPH_LEARNING_DIRGNN
    assert (
        checkpoint_payload["modular_selection"]["graph_learning"]
        == GRAPH_LEARNING_DIRGNN
    )
    assert checkpoint_payload["modular_selection"]["graph_transformation"] == (
        GRAPH_TRANSFORMATION_HETEROGRAPH
    )
    assert checkpoint_payload["graph_connectivity"] == GRAPH_CONNECTIVITY_NO_EDGES
    assert loaded_setup.backend == GRAPH_LEARNING_DIRGNN
    assert loaded_setup.modular_selection == selection
    assert isinstance(loaded_setup.model, FeatureAttentionHeterographClassifier)
    assert isinstance(
        loaded_setup.model.graph_learner,
        StructuralHeterographDirGNNClassifier,
    )


def test_dirgnn_component_graph_checkpoint_metadata_and_weights_roundtrip(
    tmp_path: Path,
) -> None:
    selection = _component_graph_selection(GRAPH_CONNECTIVITY_NO_EDGES)
    alignment_input_dim = _feature_attention_input_dim(
        FEATURE_CREATION_RAW,
        GRAPH_TRANSFORMATION_COMPONENT_GRAPH,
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
    result = LineGraphTrainResult(
        losses=[1.0],
        train_history=[],
        validation_history=[],
        best_step=1,
        best_metric=0.3,
        final_loss=1.0,
        best_metrics={"auroc": 0.3},
        final_metrics={"auroc": 0.3},
    )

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
    assert checkpoint_payload[COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD][
        "component_edge_readout"
    ] == "ordered_component_node_endpoint_readout"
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
            graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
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
            graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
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
            graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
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
    ("feature_creation", "graph_transformation", "expected_model_type"),
    [
        (
            FEATURE_CREATION_RAW,
            GRAPH_TRANSFORMATION_LINE_DIGRAPH,
            FeatureAttentionLineGraphClassifier,
        ),
        (
            FEATURE_CREATION_RAW,
            GRAPH_TRANSFORMATION_HETEROGRAPH,
            FeatureAttentionHeterographClassifier,
        ),
    ],
)
def test_build_line_graph_backend_dispatches_all_maintained_feature_attention_models(
    feature_creation: str,
    graph_transformation: str,
    expected_model_type: type[torch.nn.Module],
):
    alignment_input_dim = _feature_attention_input_dim(
        feature_creation,
        graph_transformation,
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
            graph_transformation=graph_transformation,
            graph_learning=GRAPH_LEARNING_DAGFORMER,
            graph_connectivity="observed_connectivity",
        ),
    )

    assert isinstance(setup.model, expected_model_type)
    assert setup.modular_selection is not None
    assert setup.modular_selection.feature_creation == feature_creation
    assert setup.modular_selection.graph_transformation == graph_transformation
    assert setup.feature_alignment_spec == FeatureAttentionAlignmentSpec(
        input_dim=alignment_input_dim,
        feature_creation=feature_creation,
        role_dim=2,
        role_slot_count=_feature_attention_slot_count(
            feature_creation,
            graph_transformation,
        ),
    )


def test_build_line_graph_backend_rejects_non_executable_modular_selection():
    with pytest.raises(ValueError, match="is not executable"):
        build_line_graph_backend(
            "dagformer",
            hidden_dim=16,
            num_layers=2,
            num_heads=2,
            dropout=0.1,
            top_k=None,
            feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            alignment_input_dim=_feature_attention_input_dim(
                FEATURE_CREATION_RAW,
                GRAPH_TRANSFORMATION_COMPONENT_GRAPH,
            ),
            modular_selection=ModularPipelineSelection(
                feature_creation=FEATURE_CREATION_RAW,
                feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                graph_transformation=GRAPH_TRANSFORMATION_COMPONENT_GRAPH,
                graph_learning=GRAPH_LEARNING_DAGFORMER,
                graph_connectivity="observed_connectivity",
            ),
        )


def test_resolve_support_pool_top_k_drops_top_k_for_learnable_alignment():
    assert resolve_support_pool_top_k(
        feature_alignment_spec=FeatureAttentionAlignmentSpec(
            input_dim=12,
            feature_creation=FEATURE_CREATION_RAW,
            role_dim=2,
            role_slot_count=6,
        ),
        top_k=16,
    ) is None
    assert resolve_support_pool_top_k(
        feature_alignment_spec=None,
        top_k=16,
    ) == 16


def test_save_line_graph_run_persists_best_and_final_metrics(tmp_path):
    setup = build_line_graph_backend(
        "dagformer",
        hidden_dim=16,
        num_layers=2,
        num_heads=2,
        dropout=0.1,
        top_k=None,
        alignment_input_dim=_feature_attention_input_dim(FEATURE_CREATION_RAW),
    )
    result = LineGraphTrainResult(
        losses=[1.0, 0.5],
        train_history=[
            TrainSnapshot(step=1, metrics={"train/bce": 1.0}),
            TrainSnapshot(step=2, metrics={"train/bce": 0.5}),
        ],
        validation_history=[
            ValidationSnapshot(step=5, metrics={"cmd_minus_cpr": 0.8}),
            ValidationSnapshot(step=10, metrics={"cmd_minus_cpr": 0.4}),
        ],
        best_step=10,
        best_metric=0.4,
        final_loss=0.5,
        best_metrics={"cmd_minus_cpr": 0.4, "val_bce": 0.4},
        final_metrics={"cmd_minus_cpr": 0.8, "val_bce": 0.8},
    )

    artifacts = save_line_graph_run(
        tmp_path,
        setup=setup,
        result=result,
        case_ids=["3", "4"],
        trainer_args={
            "backend": "dagformer",
            "tracking": {"wandb_run_path": "example-entity/line-graph-circuit-learning/abc123"},
        },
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
    assert metrics_payload["final_metrics"]["cmd_minus_cpr"] == 0.8
    assert metrics_payload["trainer_config"]["backend"] == "dagformer"
    assert metrics_payload["tracking"]["wandb_run_path"] == "example-entity/line-graph-circuit-learning/abc123"
    assert checkpoint_payload["support_reduce"] == "mean"
    assert checkpoint_payload["modular_selection"] == default_modular_pipeline_selection().to_dict()
    assert checkpoint_payload["feature_alignment_spec"] == RAW_FEATURE_ATTENTION_SPEC_DICT
    assert checkpoint_payload["feature_metadata"]["gradient_family"] == "single_point"
    assert artifacts.support_reduce == "mean"
    assert artifacts.run_label == "dagformer_raw_feature_attention"
    assert Path(artifacts.checkpoint_path).is_absolute()
    assert Path(artifacts.metrics_path).is_absolute()
    assert artifacts.modular_selection == default_modular_pipeline_selection().to_dict()
    assert artifacts.feature_alignment_spec == RAW_FEATURE_ATTENTION_SPEC_DICT
    assert artifacts.feature_metadata["representation_kind"] == "raw_component"


def test_save_line_graph_run_can_skip_model_checkpoint_and_writes_metrics_atomically(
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
    setup = build_line_graph_backend(
        "dagformer",
        hidden_dim=16,
        num_layers=2,
        num_heads=2,
        dropout=0.1,
        top_k=None,
        alignment_input_dim=_feature_attention_input_dim(FEATURE_CREATION_RAW),
    )
    result = LineGraphTrainResult(
        losses=[1.0],
        train_history=[],
        validation_history=[],
        best_step=1,
        best_metric=0.3,
        final_loss=1.0,
        best_metrics={"auroc": 0.3},
        final_metrics={"auroc": 0.3},
    )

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

    expected = default_modular_pipeline_selection().to_dict()
    assert checkpoint_payload["modular_selection"] == expected
    assert checkpoint_payload["feature_alignment_spec"] == RAW_FEATURE_ATTENTION_SPEC_DICT
    assert metrics_payload["modular_selection"] == expected
    assert metrics_payload["feature_alignment_spec"] == RAW_FEATURE_ATTENTION_SPEC_DICT
    assert artifacts.modular_selection == expected
    assert artifacts.feature_alignment_spec == RAW_FEATURE_ATTENTION_SPEC_DICT


def _save_default_line_graph_checkpoint(tmp_path):
    setup = build_line_graph_backend(
        "dagformer",
        hidden_dim=16,
        num_layers=2,
        num_heads=2,
        dropout=0.1,
        top_k=None,
        alignment_input_dim=_feature_attention_input_dim(FEATURE_CREATION_RAW),
    )
    result = LineGraphTrainResult(
        losses=[1.0],
        train_history=[],
        validation_history=[],
        best_step=1,
        best_metric=0.3,
        final_loss=1.0,
        best_metrics={"auroc": 0.3},
        final_metrics={"auroc": 0.3},
    )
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


def test_load_line_graph_backend_setup_from_checkpoint_rehydrates_feature_alignment_spec(tmp_path):
    setup = build_line_graph_backend(
        "dagformer",
        hidden_dim=16,
        num_layers=2,
        num_heads=2,
        dropout=0.1,
        top_k=None,
        alignment_input_dim=_feature_attention_input_dim(FEATURE_CREATION_RAW),
    )
    result = LineGraphTrainResult(
        losses=[1.0],
        train_history=[],
        validation_history=[],
        best_step=1,
        best_metric=0.3,
        final_loss=1.0,
        best_metrics={"auroc": 0.3},
        final_metrics={"auroc": 0.3},
    )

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

    assert checkpoint_payload["feature_alignment_spec"] == RAW_FEATURE_ATTENTION_SPEC_DICT
    assert loaded_setup.feature_alignment_spec == setup.feature_alignment_spec
    assert artifacts.feature_alignment_spec == RAW_FEATURE_ATTENTION_SPEC_DICT


def test_load_line_graph_backend_setup_from_checkpoint_rehydrates_feature_attention_contract(
    tmp_path,
):
    selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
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
    result = LineGraphTrainResult(
        losses=[1.0],
        train_history=[],
        validation_history=[],
        best_step=1,
        best_metric=0.3,
        final_loss=1.0,
        best_metrics={"auroc": 0.3},
        final_metrics={"auroc": 0.3},
    )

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
        graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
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
    result = LineGraphTrainResult(
        losses=[1.0],
        train_history=[],
        validation_history=[],
        best_step=1,
        best_metric=0.3,
        final_loss=1.0,
        best_metrics={"auroc": 0.3},
        final_metrics={"auroc": 0.3},
    )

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
    setup = build_line_graph_backend(
        "dagformer",
        hidden_dim=16,
        num_layers=2,
        num_heads=2,
        dropout=0.1,
        top_k=None,
        alignment_input_dim=_feature_attention_input_dim(FEATURE_CREATION_RAW),
    )
    result = LineGraphTrainResult(
        losses=[1.0],
        train_history=[],
        validation_history=[],
        best_step=1,
        best_metric=0.3,
        final_loss=1.0,
        best_metrics={"auroc": 0.3},
        final_metrics={"auroc": 0.3},
    )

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
    non_default_selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=GRAPH_TRANSFORMATION_COMPONENT_GRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity="observed_connectivity",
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
    setup = build_line_graph_backend(
        "dagformer",
        hidden_dim=16,
        num_layers=2,
        num_heads=2,
        dropout=0.1,
        top_k=None,
        alignment_input_dim=_feature_attention_input_dim(FEATURE_CREATION_RAW),
    )
    result = LineGraphTrainResult(
        losses=[1.0],
        train_history=[],
        validation_history=[],
        best_step=1,
        best_metric=0.3,
        final_loss=1.0,
        best_metrics={"auroc": 0.3},
        final_metrics={"auroc": 0.3},
    )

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
    setup = build_line_graph_backend(
        "dagformer",
        hidden_dim=16,
        num_layers=2,
        num_heads=2,
        dropout=0.1,
        top_k=None,
        alignment_input_dim=_feature_attention_input_dim(FEATURE_CREATION_RAW),
    )
    result = LineGraphTrainResult(
        losses=[1.0],
        train_history=[],
        validation_history=[],
        best_step=1,
        best_metric=0.3,
        final_loss=1.0,
        best_metrics={"auroc": 0.3},
        final_metrics={"auroc": 0.3},
    )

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
    setup = build_line_graph_backend(
        "dagformer",
        hidden_dim=16,
        num_layers=2,
        num_heads=2,
        dropout=0.1,
        top_k=None,
        alignment_input_dim=_feature_attention_input_dim(FEATURE_CREATION_RAW),
    )
    result = LineGraphTrainResult(
        losses=[1.0],
        train_history=[],
        validation_history=[],
        best_step=1,
        best_metric=0.3,
        final_loss=1.0,
        best_metrics={"auroc": 0.3},
        final_metrics={"auroc": 0.3},
    )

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

    with pytest.raises(ValueError, match="modular_selection metadata is missing graph_connectivity"):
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
    checkpoint["trainer_config"]["modular_selection"][
        "graph_connectivity"
    ] = GRAPH_CONNECTIVITY_NO_EDGES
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

    with pytest.raises(ValueError, match="top-level modular_selection.graph_connectivity"):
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
    setup = build_line_graph_backend(
        "dagformer",
        hidden_dim=16,
        num_layers=2,
        num_heads=2,
        dropout=0.1,
        top_k=None,
        alignment_input_dim=_feature_attention_input_dim(FEATURE_CREATION_RAW),
    )
    result = LineGraphTrainResult(
        losses=[1.0],
        train_history=[],
        validation_history=[],
        best_step=1,
        best_metric=0.3,
        final_loss=1.0,
        best_metrics={"auroc": 0.3},
        final_metrics={"auroc": 0.3},
    )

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
    checkpoint["feature_metadata"] = default_line_graph_feature_metadata(
        gradient_family=LineGraphGradientFamily.CLEAN_CORRUPTED,
    )
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ValueError, match="Checkpoint feature_metadata must match the backend feature contract"):
        load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )


def test_load_line_graph_backend_setup_from_checkpoint_rejects_missing_feature_metadata(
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
    )
    result = LineGraphTrainResult(
        losses=[1.0],
        train_history=[],
        validation_history=[],
        best_step=1,
        best_metric=0.3,
        final_loss=1.0,
        best_metrics={"auroc": 0.3},
        final_metrics={"auroc": 0.3},
    )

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
        match="missing required line-graph feature-contract metadata",
    ):
        load_line_graph_backend_setup_from_checkpoint(
            checkpoint_path,
            device="cpu",
        )


def test_write_comparison_summary_records_all_runs(tmp_path):
    run_a = save_line_graph_run(
        tmp_path / "dirgnn",
        setup=build_line_graph_backend(
            GRAPH_LEARNING_DIRGNN,
            hidden_dim=16,
            num_layers=2,
            num_heads=2,
            dropout=0.1,
            top_k=None,
            feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            alignment_input_dim=_feature_attention_input_dim(FEATURE_CREATION_RAW),
            modular_selection=ModularPipelineSelection(
                feature_creation=FEATURE_CREATION_RAW,
                feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
                graph_learning=GRAPH_LEARNING_DIRGNN,
                graph_connectivity="observed_connectivity",
            ),
        ),
        result=LineGraphTrainResult(
            losses=[1.0],
            train_history=[],
            validation_history=[],
            best_step=1,
            best_metric=0.3,
            final_loss=1.0,
            best_metrics={"cmd_minus_cpr": 0.3},
            final_metrics={"cmd_minus_cpr": 0.3},
        ),
        case_ids=["3", "4"],
        trainer_args={},
    )
    raw_selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity="observed_connectivity",
    )
    run_b = save_line_graph_run(
        tmp_path / "dagformer_raw_feature_attention",
        setup=build_line_graph_backend(
            "dagformer",
            hidden_dim=16,
            num_layers=2,
            num_heads=2,
            dropout=0.1,
            top_k=None,
            feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            alignment_input_dim=12,
            feature_attention_role_dim=2,
            modular_selection=raw_selection,
        ),
        result=LineGraphTrainResult(
            losses=[1.0],
            train_history=[],
            validation_history=[],
            best_step=1,
            best_metric=0.2,
            final_loss=1.0,
            best_metrics={"cmd_minus_cpr": 0.2},
            final_metrics={"cmd_minus_cpr": 0.2},
        ),
        case_ids=["3", "4"],
        trainer_args={},
    )

    summary_path = write_comparison_summary(
        tmp_path / "comparison_summary.json",
        benchmark="interpbench",
        case_ids=["3", "4"],
        runs=[run_a, run_b],
    )
    payload = json.loads(summary_path.read_text())

    assert payload["benchmark"] == "interpbench"
    assert payload["case_ids"] == ["3", "4"]
    assert payload["training_benchmark"] == "interpbench"
    assert payload["training_case_ids"] == ["3", "4"]
    assert [run["backend"] for run in payload["runs"]] == ["dirgnn", "dagformer"]
    assert [run["run_label"] for run in payload["runs"]] == [
        "dirgnn_raw_feature_attention",
        "dagformer_raw_feature_attention",
    ]
    assert payload["runs"][0]["support_reduce"] == "mean"
    assert payload["runs"][0]["feature_metadata"]["gradient_family"] == "single_point"
    assert payload["runs"][0]["feature_metadata"]["representation_kind"] == "raw_component"
    assert payload["runs"][1]["support_reduce"] == "mean"
    assert payload["runs"][1]["feature_alignment_spec"]["alignment_kind"] == FEATURE_ALIGNMENT_FEATURE_ATTENTION


def test_write_comparison_summary_records_heldout_evaluations(tmp_path):
    summary_path = write_comparison_summary(
        tmp_path / "comparison_summary.json",
        benchmark="interpbench",
        case_ids=["3", "4"],
        runs=[],
        heldout_evaluations={
            "dagformer": {
                "mib": {
                    "path": "/tmp/mib_eval.json",
                    "macro_metrics": {"val": {"cmd_minus_cpr": 0.2}},
                }
            }
        },
    )
    payload = json.loads(summary_path.read_text())

    assert payload["heldout_evaluations"]["dagformer"]["mib"]["path"] == "/tmp/mib_eval.json"


def test_line_graph_metrics_artifact_matches_requires_matching_hpo_selection(tmp_path):
    metrics_path = tmp_path / "line_graph_dagformer_metrics.json"
    payload = {
        "backend": "dagformer",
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

    write_artifact_lock(
        tmp_path / "artifact_lock.json",
        build_artifact_lock_payload(tmp_path, artifact_set="line-graph-metrics"),
    )
    metrics_path.write_text(json.dumps(payload, indent=2, sort_keys=True))

    assert not line_graph_metrics_artifact_matches(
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


def test_summarize_line_graph_evaluation_macro_averages_per_split():
    summary = summarize_line_graph_evaluation(
        {
            "a": {
                "val": {"cmd_minus_cpr": 1.0, "auroc": 0.2},
                "test": {"cmd_minus_cpr": 0.4},
            },
            "b": {
                "val": {"cmd_minus_cpr": 0.0, "auroc": 0.6},
                "test": {"cmd_minus_cpr": 0.2},
            },
        }
    )

    assert summary["val"]["cmd_minus_cpr"] == pytest.approx(0.5)
    assert summary["val"]["auroc"] == pytest.approx(0.4)
    assert summary["test"]["cmd_minus_cpr"] == pytest.approx(0.3)


def test_write_line_graph_evaluation_persists_macro_metrics(tmp_path):
    output_path = write_line_graph_evaluation(
        tmp_path / "eval.json",
        benchmark="interpbench",
        backend="dagformer",
        checkpoint_path="/tmp/model.pt",
        case_ids=["3"],
        results={"3": {"val": {"auroc": 0.7, "cmd_minus_cpr": 0.1}}},
        case_artifacts={
            "3": {
                "val": {
                    "predicted_edge_indices": [1, 4],
                    "binary_threshold": 0.5,
                },
            },
        },
        runtime_timings={
            "3": {
                "val": {
                    "schema_version": 1,
                    "total_s": 1.0,
                    "stages": {"prediction_s": 0.3},
                    "metadata": {"backend": "dagformer"},
                },
            },
        },
        feature_metadata=default_line_graph_feature_metadata(),
    )
    payload = json.loads(output_path.read_text())

    assert payload["backend"] == "dagformer"
    assert payload["feature_metadata"]["gradient_family"] == "single_point"
    assert payload["macro_metrics"]["val"]["auroc"] == 0.7
    assert payload["case_artifacts"]["3"]["val"]["predicted_edge_indices"] == [1, 4]
    assert payload["runtime_timings"]["3"]["val"]["stages"]["prediction_s"] == 0.3


def test_build_mib_validation_contexts_uses_canonical_test_split():
    store = SimpleNamespace(
        load_raw_graph=lambda: "raw-graph",
        manifest=FeatureBankCaseManifest(
            benchmark="mib",
            case_id="gpt2_ioi",
            feature_version=DEMO_FEATURE_VERSION,
            graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=1, num_edges=1),
            shards=(),
            metadata=_mib_localization_metadata("gpt2_ioi"),
        )
    )

    with patch(
        "mi.importance.training.line_graph_experiment.build_cached_circuit_graph_data",
        return_value="cached-graph",
    ), patch(
        "mi.importance.training.line_graph_experiment.tl_model_parallel_n_devices_for_feature_bank",
        return_value=2,
    ), patch(
        "mi.importance.training.line_graph_experiment.load_mib_validation_context",
        return_value="context",
    ) as mock_loader:
        contexts = build_mib_validation_contexts(
            {"gpt2_ioi": store},
            split=LineGraphSplit.TEST,
            batch_size=7,
            device="cpu",
        )

    assert contexts == {"gpt2_ioi": "context"}
    mock_loader.assert_called_once_with(
        "gpt2_ioi",
        expected_identity=_mib_localization_identity("gpt2_ioi"),
        split=LineGraphSplit.TEST,
        batch_size=7,
        device="cpu",
        n_devices=2,
        graph_data="cached-graph",
    )


def test_build_mib_validation_contexts_forwards_explicit_n_devices():
    store = SimpleNamespace(
        load_raw_graph=lambda: "raw-graph",
        manifest=FeatureBankCaseManifest(
            benchmark="mib",
            case_id="qwen2.5_ioi",
            feature_version=DEMO_FEATURE_VERSION,
            graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=1, num_edges=1),
            shards=(),
            metadata=_mib_localization_metadata("qwen2.5_ioi"),
        )
    )

    with patch(
        "mi.importance.training.line_graph_experiment.build_cached_circuit_graph_data",
        return_value="cached-graph",
    ), patch(
        "mi.importance.training.line_graph_experiment.load_mib_validation_context",
        return_value="context",
    ) as mock_loader:
        contexts = build_mib_validation_contexts(
            {"qwen2.5_ioi": store},
            split=LineGraphSplit.TEST,
            batch_size=5,
            device="cuda:0",
            n_devices=2,
        )

    assert contexts == {"qwen2.5_ioi": "context"}
    mock_loader.assert_called_once_with(
        "qwen2.5_ioi",
        expected_identity=_mib_localization_identity("qwen2.5_ioi"),
        split=LineGraphSplit.TEST,
        batch_size=5,
        device="cuda:0",
        n_devices=2,
        graph_data="cached-graph",
    )


def test_build_mib_task_validation_contexts_forwards_explicit_n_devices():
    store = SimpleNamespace(
        load_raw_graph=lambda: "raw-graph",
        manifest=FeatureBankCaseManifest(
            benchmark="mib",
            case_id="qwen2.5_ioi",
            feature_version=DEMO_FEATURE_VERSION,
            graph=FeatureBankGraphSpec(
                relative_path="graph.pt",
                num_nodes=1,
                num_edges=1,
            ),
            shards=(),
            metadata=_mib_localization_metadata("qwen2.5_ioi"),
        ),
    )

    with patch(
        "mi.importance.training.line_graph_experiment.build_cached_circuit_graph_data",
        return_value="cached-graph",
    ), patch(
        "mi.importance.training.line_graph_experiment.load_mib_validation_contexts",
        return_value={LineGraphSplit.TEST: "context"},
    ) as mock_loader:
        contexts = build_mib_task_validation_contexts(
            store,
            splits=(LineGraphSplit.TEST,),
            batch_size=5,
            device="cuda:0",
            n_devices=3,
        )

    assert contexts == {LineGraphSplit.TEST: "context"}
    mock_loader.assert_called_once_with(
        "qwen2.5_ioi",
        expected_identity=_mib_localization_identity("qwen2.5_ioi"),
        splits=(LineGraphSplit.TEST,),
        batch_size=5,
        device="cuda:0",
        n_devices=3,
        graph_data="cached-graph",
    )


def test_build_mib_validation_contexts_does_not_require_legacy_split_metadata():
    store = SimpleNamespace(
        load_raw_graph=lambda: "raw-graph",
        manifest=FeatureBankCaseManifest(
            benchmark="mib",
            case_id="qwen2.5_ioi",
            feature_version=DEMO_FEATURE_VERSION,
            graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=1, num_edges=1),
            shards=(),
            metadata=_mib_localization_metadata("qwen2.5_ioi"),
        )
    )

    with patch(
        "mi.importance.training.line_graph_experiment.build_cached_circuit_graph_data",
        return_value="cached-graph",
    ), patch(
        "mi.importance.training.line_graph_experiment.load_mib_validation_context",
        return_value="context",
    ) as mock_loader:
        contexts = build_mib_validation_contexts(
            {"qwen2.5_ioi": store},
            split=LineGraphSplit.TEST,
            batch_size=5,
            device="cuda:0",
            n_devices=2,
        )

    assert contexts == {"qwen2.5_ioi": "context"}
    mock_loader.assert_called_once_with(
        "qwen2.5_ioi",
        expected_identity=_mib_localization_identity("qwen2.5_ioi"),
        split=LineGraphSplit.TEST,
        batch_size=5,
        device="cuda:0",
        n_devices=2,
        graph_data="cached-graph",
    )


def test_build_interpbench_validation_contexts_uses_cached_raw_graph():
    store = SimpleNamespace(
        manifest=FeatureBankCaseManifest(
            benchmark="interpbench",
            case_id="3",
            feature_version=DEMO_FEATURE_VERSION,
            graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=1, num_edges=1),
            shards=(),
            metadata={},
        )
    )
    store.load_raw_graph = lambda: "raw-graph"

    with patch(
        "mi.importance.training.line_graph_experiment.load_interpbench_validation_context",
        return_value="context",
    ) as mock_loader:
        contexts = build_interpbench_validation_contexts(
            {"3": store},
            device="cpu",
        )

    assert contexts == {"3": "context"}
    mock_loader.assert_called_once_with(
        "3",
        raw_graph="raw-graph",
        device="cpu",
    )


def test_evaluate_line_graph_setup_dispatches_to_contexts_and_returns_metrics():
    calls: list[tuple[int | None, int | None, str | None]] = []
    raw_graph = SimpleNamespace(
        edge_records=[
            SimpleNamespace(edge_name="input->a0", src_name="input", dst_name="a0"),
            SimpleNamespace(edge_name="a0->out", src_name="a0", dst_name="out"),
        ],
    )
    dense_pool = DensePromptPool(
        pool=None,
        line_graph=SimpleNamespace(),
        dense_features=torch.ones(1, 2, 4),
        node_labels=torch.tensor([1.0, 0.0]),
        original_edge_index=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        position_mask=torch.ones(1, 1, dtype=torch.bool),
        clean_inputs=torch.ones(1, 3, dtype=torch.long),
        corrupt_inputs=torch.ones(1, 3, dtype=torch.long),
    )
    store = SimpleNamespace(
        manifest=FeatureBankCaseManifest(
            benchmark="interpbench",
            case_id="3",
            feature_version=DEMO_FEATURE_VERSION,
            graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=2, num_edges=2),
            shards=(),
            metadata=default_line_graph_feature_metadata(),
        ),
        load_raw_graph=lambda: raw_graph,
        load_support_episode=lambda split, alignment_spec=None, top_k=None, device="cpu", interpbench_eval_example_count=None, support_materialize_batch_size=None, graph_connectivity=None, materialize_complete_dag=False: (
            calls.append((interpbench_eval_example_count, support_materialize_batch_size, graph_connectivity)),
            LineGraphEpisode(
                benchmark="interpbench",
                case_id="3",
                split=split,
                support=dense_pool,
                query=dense_pool,
                behavior=FeatureBankBehaviorPayload(
                    pool=None,
                    clean_inputs=torch.ones(1, 3, dtype=torch.long),
                    corrupt_inputs=torch.ones(1, 3, dtype=torch.long),
                    baseline_outputs=torch.ones(1, 3, 2),
                ),
            ),
        )[1]
    )
    setup = SimpleNamespace(
        backend="fake",
        dagformer_operator_contract=None,
        model=SimpleNamespace(to=lambda device: None, eval=lambda: None),
        predict_fn=lambda model, episode, support_reduce: torch.tensor([0.2, 0.8]),
        feature_alignment_spec=None,
        top_k=1,
        support_reduce="mean",
        graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
        feature_metadata=build_line_graph_backend(
            "dagformer",
            hidden_dim=16,
            num_layers=2,
            num_heads=2,
            dropout=0.1,
            top_k=None,
            alignment_input_dim=_feature_attention_input_dim(FEATURE_CREATION_RAW),
        ).feature_metadata,
    )

    with patch(
        "mi.importance.training.line_graph_experiment.preflight_support_pool_contracts",
        return_value=None,
    ), patch(
        "mi.importance.training.line_graph_experiment.build_interpbench_validation_contexts",
        return_value={"3": SimpleNamespace(evaluate_edge_scores=lambda scores: {"auroc": float(scores.sum())})},
    ) as mock_build_contexts:
        case_outputs: dict[str, dict[str, dict[str, object]]] = {}
        runtime_timings: dict[str, dict[str, dict[str, object]]] = {}
        results = evaluate_line_graph_setup(
            setup,
            {"3": store},
            benchmark="interpbench",
            splits=[LineGraphSplit.VAL],
            batch_size=4,
            device="cpu",
            interpbench_eval_example_count=100,
            case_outputs=case_outputs,
            runtime_timings=runtime_timings,
        )

    assert results == {"3": {"val": {"auroc": 1.0}}}
    assert runtime_timings["3"]["val"]["schema_version"] == 1
    assert set(runtime_timings["3"]["val"]["stages"]) >= {
        "load_s",
        "support_feature_construction_s",
        "prediction_s",
        "metrics_s",
    }
    assert case_outputs["3"]["val"]["predicted_edge_indices"] == [1]
    assert case_outputs["3"]["val"]["top_edges"][0]["edge_index"] == 1
    assert case_outputs["3"]["val"]["top_edges"][0]["edge_name"] == "a0->out"
    assert calls == [(100, 4, GRAPH_CONNECTIVITY_NO_EDGES)]
    mock_build_contexts.assert_called_once_with(
        {"3": store},
        device="cpu",
    )


def test_evaluate_line_graph_setup_drops_top_k_for_learnable_support_loading():
    calls: list[tuple[object | None, int | None, int | None, int | None, str | None]] = []
    dense_pool = DensePromptPool(
        pool=None,
        line_graph=SimpleNamespace(),
        dense_features=torch.ones(1, 2, 4),
        node_labels=torch.tensor([1.0, 0.0]),
        original_edge_index=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        position_mask=torch.ones(1, 1, dtype=torch.bool),
        clean_inputs=torch.ones(1, 3, dtype=torch.long),
        corrupt_inputs=torch.ones(1, 3, dtype=torch.long),
    )
    store = SimpleNamespace(
        manifest=FeatureBankCaseManifest(
            benchmark="interpbench",
            case_id="3",
            feature_version=DEMO_FEATURE_VERSION,
            graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=2, num_edges=2),
            shards=(),
            metadata=default_line_graph_feature_metadata(),
        ),
        load_support_episode=lambda split, *, alignment_spec=None, top_k=None, device="cpu", interpbench_eval_example_count=None, support_materialize_batch_size=None, graph_connectivity=None, materialize_complete_dag=False: (
            calls.append((alignment_spec, top_k, interpbench_eval_example_count, support_materialize_batch_size, graph_connectivity)),
            LineGraphEpisode(
                benchmark="interpbench",
                case_id="3",
                split=split,
                support=dense_pool,
                query=dense_pool,
                behavior=FeatureBankBehaviorPayload(
                    pool=None,
                    clean_inputs=torch.ones(1, 3, dtype=torch.long),
                    corrupt_inputs=torch.ones(1, 3, dtype=torch.long),
                    baseline_outputs=torch.ones(1, 3, 2),
                ),
            ),
        )[1],
    )
    setup = SimpleNamespace(
        backend="fake",
        dagformer_operator_contract=None,
        model=SimpleNamespace(to=lambda device: None, eval=lambda: None),
        predict_fn=lambda model, episode, support_reduce: torch.tensor([0.2, 0.8]),
        feature_alignment_spec=FeatureAttentionAlignmentSpec(
            input_dim=12,
            feature_creation=FEATURE_CREATION_RAW,
            role_dim=2,
            role_slot_count=6,
        ),
        top_k=8,
        support_reduce="mean",
        graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
        feature_metadata=build_line_graph_backend(
            "dagformer",
            hidden_dim=16,
            num_layers=2,
            num_heads=2,
            dropout=0.1,
            top_k=None,
            alignment_input_dim=_feature_attention_input_dim(FEATURE_CREATION_RAW),
        ).feature_metadata,
    )

    with patch(
        "mi.importance.training.line_graph_experiment.preflight_support_pool_contracts",
        return_value=None,
    ), patch(
        "mi.importance.training.line_graph_experiment.build_interpbench_validation_contexts",
        return_value={"3": SimpleNamespace(evaluate_edge_scores=lambda _scores: {"auroc": 1.0})},
    ):
        evaluate_line_graph_setup(
            setup,
            {"3": store},
            benchmark="interpbench",
            splits=[LineGraphSplit.VAL],
            batch_size=4,
            device="cpu",
            interpbench_eval_example_count=100,
        )

    assert calls == [(setup.feature_alignment_spec, None, 100, 4, GRAPH_CONNECTIVITY_NO_EDGES)]


class _StubMIBArtifactEvaluationContext(MIBArtifactEvaluationContext):
    def __init__(self, metrics: dict[str, float]):
        self.metrics = metrics

    def evaluate_edge_scores(self, edge_scores: torch.Tensor) -> dict[str, float]:
        del edge_scores
        return self.metrics


def test_mib_setup_uses_public_test_context_and_artifact_wrapper():
    support_splits: list[LineGraphSplit] = []
    wrapped_contexts: list[tuple[str, LineGraphSplit, object]] = []
    store = SimpleNamespace(
        manifest=SimpleNamespace(benchmark="mib", case_id="gpt2_ioi"),
        load_support_episode=lambda split, **kwargs: (
            support_splits.append(split),
            object(),
        )[1],
    )
    setup = SimpleNamespace(
        backend="fake",
        dagformer_operator_contract=None,
        model=SimpleNamespace(to=lambda device: None, eval=lambda: None),
        predict_fn=lambda model, episode, support_reduce: torch.tensor([0.2, 0.8]),
        feature_alignment_spec=None,
        top_k=1,
        support_reduce="mean",
        graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
        materialize_complete_dag=False,
    )
    context = SimpleNamespace(
        evaluate_edge_scores=lambda scores: {
            "cpr": float(scores.sum()),
            "cmd": 0.2,
        }
    )
    artifact_context = _StubMIBArtifactEvaluationContext(
        {"cpr": 1.0, "cmd": 0.2}
    )

    with patch(
        "mi.importance.training.line_graph_experiment.validate_store_metadata_compatibility"
    ), patch(
        "mi.importance.training.line_graph_experiment.validate_mib_localization_manifest"
    ), patch(
        "mi.importance.training.line_graph_experiment.preflight_support_pool_contracts"
    ) as preflight, patch(
        "mi.importance.training.line_graph_experiment.build_mib_validation_contexts",
        return_value={"gpt2_ioi": context},
    ), patch(
        "mi.importance.training.line_graph_experiment.profile_episode_support"
    ):
        results = evaluate_line_graph_setup(
            setup,
            {"gpt2_ioi": store},
            benchmark="mib",
            splits=[LineGraphSplit.TEST],
            batch_size=4,
            device="cpu",
            mib_context_wrapper=lambda case_id, split, raw_context: (
                wrapped_contexts.append((case_id, split, raw_context))
                or artifact_context
            ),
        )

    assert support_splits == [LineGraphSplit.TEST]
    assert results == {
        "gpt2_ioi": {
            "test": {"cpr": 1.0, "cmd": 0.2}
        }
    }
    assert preflight.call_args.kwargs["splits"] == (LineGraphSplit.TEST,)
    assert wrapped_contexts == [(
        "gpt2_ioi",
        LineGraphSplit.TEST,
        context,
    )]


def test_mib_setup_rejects_invalid_metrics_before_export():
    store = SimpleNamespace(
        manifest=SimpleNamespace(benchmark="mib", case_id="gpt2_ioi"),
        load_support_episode=lambda split, **kwargs: object(),
    )
    setup = SimpleNamespace(
        backend="fake",
        dagformer_operator_contract=None,
        model=SimpleNamespace(to=lambda device: None, eval=lambda: None),
        predict_fn=lambda model, episode, support_reduce: torch.tensor([0.2, 0.8]),
        feature_alignment_spec=None,
        top_k=1,
        support_reduce="mean",
        graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
        materialize_complete_dag=False,
    )
    context = SimpleNamespace()
    artifact_context = _StubMIBArtifactEvaluationContext(
        {
            "cpr": float("nan"),
            "cmd": 0.2,
        }
    )

    with patch(
        "mi.importance.training.line_graph_experiment.validate_store_metadata_compatibility"
    ), patch(
        "mi.importance.training.line_graph_experiment.validate_mib_localization_manifest"
    ), patch(
        "mi.importance.training.line_graph_experiment.preflight_support_pool_contracts"
    ), patch(
        "mi.importance.training.line_graph_experiment.build_mib_validation_contexts",
        return_value={"gpt2_ioi": context},
    ), patch(
        "mi.importance.training.line_graph_experiment.profile_episode_support"
    ):
        with pytest.raises(ValueError, match="metric 'cpr' must be finite"):
            evaluate_line_graph_setup(
                setup,
                {"gpt2_ioi": store},
                benchmark="mib",
                splits=[LineGraphSplit.TEST],
                batch_size=4,
                device="cpu",
                mib_context_wrapper=(
                    lambda _case_id, _split, _context: artifact_context
                ),
            )


def test_mib_setup_requires_artifact_first_context_wrapper():
    store = SimpleNamespace(
        manifest=SimpleNamespace(benchmark="mib", case_id="gpt2_ioi"),
    )

    with pytest.raises(ValueError, match="importances.json context wrapper"):
        evaluate_line_graph_setup(
            SimpleNamespace(
                backend="fake",
                dagformer_operator_contract=None,
            ),
            {"gpt2_ioi": store},
            benchmark="mib",
            splits=[LineGraphSplit.TEST],
            batch_size=4,
            device="cpu",
        )


def test_mib_case_store_uses_public_test_localization_context():
    support_splits: list[LineGraphSplit] = []
    store = SimpleNamespace(
        manifest=SimpleNamespace(benchmark="mib", case_id="qwen2.5_mcqa"),
        load_support_episode=lambda split, **kwargs: (
            support_splits.append(split),
            object(),
        )[1],
    )
    setup = SimpleNamespace(
        backend="fake",
        dagformer_operator_contract=None,
        model=SimpleNamespace(to=lambda device: None, eval=lambda: None),
        predict_fn=lambda model, episode, support_reduce: torch.tensor([0.4]),
        feature_alignment_spec=None,
        top_k=1,
        support_reduce="mean",
        graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
        materialize_complete_dag=True,
    )
    context = _StubMIBArtifactEvaluationContext(
        {
            "cpr": 0.7,
            "cmd": 0.4,
        }
    )

    with patch(
        "mi.importance.training.line_graph_experiment.validate_store_metadata_compatibility"
    ), patch(
        "mi.importance.training.line_graph_experiment.validate_mib_localization_manifest"
    ), patch(
        "mi.importance.training.line_graph_experiment.preflight_support_pool_contracts"
    ) as preflight, patch(
        "mi.importance.training.line_graph_experiment.profile_episode_support"
    ):
        results = evaluate_line_graph_case_store(
            setup,
            store,
            split_contexts={LineGraphSplit.TEST: context},
            device="cpu",
        )

    assert support_splits == [LineGraphSplit.TEST]
    assert set(results) == {"test"}
    assert preflight.call_args.kwargs["splits"] == (LineGraphSplit.TEST,)


def test_mib_case_store_rejects_non_artifact_context():
    store = SimpleNamespace(
        manifest=SimpleNamespace(benchmark="mib", case_id="gpt2_ioi"),
    )

    with patch(
        "mi.importance.training.line_graph_experiment.validate_mib_localization_manifest"
    ), pytest.raises(TypeError, match="artifact-first split contexts"):
        evaluate_line_graph_case_store(
            SimpleNamespace(
                backend="fake",
                dagformer_operator_contract=None,
            ),
            store,
            split_contexts={LineGraphSplit.TEST: SimpleNamespace()},
            device="cpu",
        )


def test_mib_case_store_rejects_invalid_metrics_before_recording():
    store = SimpleNamespace(
        manifest=SimpleNamespace(benchmark="mib", case_id="qwen2.5_mcqa"),
        load_support_episode=lambda split, **kwargs: object(),
    )
    setup = SimpleNamespace(
        backend="fake",
        dagformer_operator_contract=None,
        model=SimpleNamespace(to=lambda device: None, eval=lambda: None),
        predict_fn=lambda model, episode, support_reduce: torch.tensor([0.4]),
        feature_alignment_spec=None,
        top_k=1,
        support_reduce="mean",
        graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
        materialize_complete_dag=True,
    )
    context = _StubMIBArtifactEvaluationContext(
        {
            "cpr": 0.7,
            "cmd": float("inf"),
        }
    )

    with patch(
        "mi.importance.training.line_graph_experiment.validate_store_metadata_compatibility"
    ), patch(
        "mi.importance.training.line_graph_experiment.validate_mib_localization_manifest"
    ), patch(
        "mi.importance.training.line_graph_experiment.preflight_support_pool_contracts"
    ), patch(
        "mi.importance.training.line_graph_experiment.profile_episode_support"
    ):
        with pytest.raises(ValueError, match="metric 'cmd' must be finite"):
            evaluate_line_graph_case_store(
                setup,
                store,
                split_contexts={LineGraphSplit.TEST: context},
                device="cpu",
            )


@pytest.mark.parametrize(
    "splits",
    [[LineGraphSplit.VAL], [LineGraphSplit.TRAIN], [LineGraphSplit.TEST, LineGraphSplit.VAL]],
)
def test_required_mib_eval_pools_reject_noncanonical_splits(splits):
    with pytest.raises(ValueError, match="exactly --splits=test"):
        required_mib_eval_feature_bank_pools(splits)


def test_required_mib_eval_pools_are_only_public_test_localization_context():
    assert required_mib_eval_feature_bank_pools([LineGraphSplit.TEST]) == (
        FeatureBankPool.TEST_SUPPORT,
    )


def test_preflight_support_pool_contracts_wraps_store_errors():
    store = SimpleNamespace(
        manifest=FeatureBankCaseManifest(
            benchmark="interpbench",
            case_id="broken",
            feature_version=DEMO_FEATURE_VERSION,
            graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=1, num_edges=1),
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

    with pytest.raises(RuntimeError, match="Support-pool preflight failed"):
        preflight_support_pool_contracts({"broken": store}, splits=(LineGraphSplit.TRAIN,))


def test_preflight_support_pool_contracts_validates_grouped_payloads_uncached(monkeypatch):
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
            graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=1, num_edges=1),
            shards=(),
            metadata={},
        ),
        load_raw_graph=lambda: raw_graph,
        load_pool_payload=load_pool_payload,
    )

    monkeypatch.setattr(
        "mi.importance.training.line_graph_experiment.load_grouped_edge_dynamic_payload",
        lambda seen_graph, seen_payload: calls.append((seen_graph, seen_payload)),
    )

    preflight_support_pool_contracts({"ok": store}, splits=(LineGraphSplit.TRAIN,))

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

    preflight_support_pool_contracts({"runtime": store}, splits=(LineGraphSplit.TRAIN,))


def test_preflight_support_pool_contracts_materializes_interpbench_sampled_eval(monkeypatch):
    eval_calls: list[tuple[LineGraphSplit, int, int | None, str]] = []

    store = SimpleNamespace(
        manifest=FeatureBankCaseManifest(
            benchmark="interpbench",
            case_id="ok",
            feature_version=DEMO_FEATURE_VERSION,
            graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=1, num_edges=1),
            shards=(),
            metadata={},
        ),
        load_raw_graph=lambda: object(),
        preflight_interpbench_eval_support_payload=lambda split, *, example_count, batch_size=None, device="cpu": eval_calls.append(
            (split, example_count, batch_size, str(device))
        ),
    )

    monkeypatch.setattr(
        "mi.importance.training.line_graph_experiment.load_grouped_edge_dynamic_payload",
        lambda _raw_graph, _payload: (_ for _ in ()).throw(
            AssertionError("cached shard loader should not run for sampled eval")
        ),
    )

    preflight_support_pool_contracts(
        {"ok": store},
        splits=(LineGraphSplit.VAL,),
        interpbench_eval_example_count=100,
        batch_size=7,
        device="cuda",
    )

    assert eval_calls == [(LineGraphSplit.VAL, 100, 7, "cuda")]


def test_preflight_support_pool_contracts_materializes_runtime_sampled_eval_before_eval():
    eval_calls: list[tuple[LineGraphSplit, int, int | None, str]] = []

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
        preflight_interpbench_eval_support_payload=lambda split, *, example_count, batch_size=None, device="cpu": eval_calls.append(
            (split, example_count, batch_size, str(device))
        ),
    )

    preflight_support_pool_contracts(
        {"runtime": store},
        splits=(LineGraphSplit.VAL,),
        interpbench_eval_example_count=100,
        batch_size=7,
        device="cuda",
    )

    assert eval_calls == [(LineGraphSplit.VAL, 100, 7, "cuda")]


def test_build_interpbench_validation_fns_wraps_structural_contexts():
    store = SimpleNamespace(
        manifest=FeatureBankCaseManifest(
            benchmark="interpbench",
            case_id="3",
            feature_version=DEMO_FEATURE_VERSION,
            graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=1, num_edges=1),
            shards=(),
            metadata={},
        ),
    )
    store.load_raw_graph = lambda: "raw-graph"

    with patch(
        "mi.importance.training.line_graph_experiment.load_interpbench_validation_context",
        return_value=SimpleNamespace(evaluate_edge_scores=lambda scores: {"cmd_minus_cpr": 0.1}),
    ) as mock_loader:
        validation_fns = build_interpbench_validation_fns(
            {"3": store},
            device="cpu",
        )

        assert mock_loader.call_count == 0
        assert validation_fns.stats_snapshot() == {
            "callbacks_built": 0.0,
            "callback_build_s": 0.0,
        }
        callback = validation_fns["3"]
        assert callback(torch.tensor([1.0])) == {"cmd_minus_cpr": 0.1}
        assert mock_loader.call_count == 1
        assert validation_fns.stats_snapshot()["callbacks_built"] == 1.0

    mock_loader.assert_called_once_with(
        "3",
        raw_graph="raw-graph",
        device="cpu",
    )


def test_prewarm_support_pool_caches_visits_all_requested_splits():
    calls: list[tuple[LineGraphSplit, object | None, int | None, str, str, int | None]] = []
    store = SimpleNamespace(
        manifest=FeatureBankCaseManifest(
            benchmark="interpbench",
            case_id="3",
            feature_version=DEMO_FEATURE_VERSION,
            graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=1, num_edges=1),
            shards=(),
            metadata={},
        ),
        load_support_episode=lambda split, *, alignment_spec=None, top_k, device="cpu", graph_connectivity=None, materialize_complete_dag=False, interpbench_eval_example_count=None, support_materialize_batch_size=None: calls.append(
            (split, alignment_spec, top_k, device, graph_connectivity, interpbench_eval_example_count)
        ),
    )

    prewarm_support_pool_caches(
        {"3": store},
        splits=(LineGraphSplit.TRAIN, LineGraphSplit.VAL),
        top_k=8,
        graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
    )

    assert calls == [
        (LineGraphSplit.TRAIN, None, 8, "cpu", GRAPH_CONNECTIVITY_NO_EDGES, None),
        (LineGraphSplit.VAL, None, 8, "cpu", GRAPH_CONNECTIVITY_NO_EDGES, None),
    ]


def test_prewarm_support_pool_caches_can_use_sampled_validation_eval():
    calls: list[tuple[LineGraphSplit, object | None, int | None, str, str | None, int | None]] = []
    store = SimpleNamespace(
        manifest=FeatureBankCaseManifest(
            benchmark="interpbench",
            case_id="3",
            feature_version=DEMO_FEATURE_VERSION,
            graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=1, num_edges=1),
            shards=(),
            metadata={},
        ),
        load_support_episode=lambda split, *, alignment_spec=None, top_k, device="cpu", graph_connectivity=None, materialize_complete_dag=False, interpbench_eval_example_count=None, support_materialize_batch_size=None: calls.append(
            (split, alignment_spec, top_k, device, graph_connectivity, interpbench_eval_example_count)
        ),
    )

    prewarm_support_pool_caches(
        {"3": store},
        splits=(LineGraphSplit.TRAIN, LineGraphSplit.VAL),
        top_k=8,
        validation_interpbench_example_count=100,
    )

    assert calls == [
        (LineGraphSplit.TRAIN, None, 8, "cpu", GRAPH_CONNECTIVITY_OBSERVED, None),
        (LineGraphSplit.VAL, None, 8, "cpu", GRAPH_CONNECTIVITY_OBSERVED, 100),
    ]


@pytest.mark.parametrize(
    "feature_alignment_spec",
    [
        FeatureAttentionAlignmentSpec(
            input_dim=12,
            feature_creation=FEATURE_CREATION_RAW,
            role_dim=2,
            role_slot_count=6,
        ),
    ],
)
def test_prewarm_support_pool_caches_skips_learnable_alignment(feature_alignment_spec):
    calls: list[LineGraphSplit] = []
    store = SimpleNamespace(
        manifest=FeatureBankCaseManifest(
            benchmark="interpbench",
            case_id="3",
            feature_version=DEMO_FEATURE_VERSION,
            graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=1, num_edges=1),
            shards=(),
            metadata={},
        ),
        load_support_episode=lambda split, **_kwargs: calls.append(split),
    )

    prewarm_support_pool_caches(
        {"3": store},
        splits=(LineGraphSplit.TRAIN, LineGraphSplit.VAL),
        top_k=None,
        feature_alignment_spec=feature_alignment_spec,
    )

    assert calls == []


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
                tensors=(FeatureTensorSpec(key="clean_inputs", shape=(1, 2), dtype="int64"),),
            )
            for pool in pools
        ),
        metadata={},
    )


def test_default_train_case_ids_keeps_full_staged_order(
    monkeypatch,
    tmp_path,
):
    layout = FeatureBankLayout(tmp_path)
    for case_id in ("beta", "interpbench_ioi", "alpha", "173"):
        write_feature_bank_manifest(
            layout,
            _manifest_for_case(
                case_id,
                FeatureBankPool.TRAIN_SUPPORT,
                FeatureBankPool.VAL_SUPPORT,
                benchmark="interpbench",
            ),
        )

    monkeypatch.setattr(
        "mi.importance.training.line_graph_experiment.default_staged_structural_case_bank_ids",
        lambda **kwargs: (
            ["alpha", "interpbench_ioi", "beta", "173"]
            if kwargs.get("include_ioi")
            else ["alpha", "beta", "173", "missing_official"]
        ),
    )
    def _fake_build_split(*, data_root=None, **_kwargs):
        del data_root
        return SimpleNamespace(
            trainval_case_ids=("alpha", "beta", "173"),
            test_case_ids=("heldout_case",),
        )

    monkeypatch.setattr(
        "mi.importance.training.line_graph_experiment.build_staged_structural_program_split_manifest",
        _fake_build_split,
    )

    with pytest.raises(ValueError, match="missing required full-bank cases"):
        default_train_case_ids(layout)
    assert default_train_case_ids(layout, include_ioi=True) == [
        "alpha",
        "interpbench_ioi",
        "beta",
        "173",
    ]
    assert default_train_case_ids(
        layout,
        require_curated_additional_tracrbench=False,
    ) == ["alpha", "beta", "173"]


def test_default_interpbench_test_case_ids_preserves_staged_heldout_partition(
    monkeypatch,
    tmp_path,
):
    layout = FeatureBankLayout(tmp_path)
    for case_id in ("67", "71", "3"):
        write_feature_bank_manifest(
            layout,
            _manifest_for_case(
                case_id,
                FeatureBankPool.VAL_SUPPORT,
                benchmark="interpbench",
            ),
        )

    monkeypatch.setattr(
        "mi.importance.training.line_graph_experiment.default_staged_structural_case_bank_ids",
        lambda **_kwargs: ["67", "71", "3", "missing_official"],
    )
    monkeypatch.setattr(
        "mi.importance.training.line_graph_experiment.build_staged_structural_program_split_manifest",
        lambda **_kwargs: SimpleNamespace(
            trainval_case_ids=("3",),
            test_case_ids=("67", "71"),
        ),
    )

    with pytest.raises(ValueError, match="missing required full-bank cases"):
        default_interpbench_test_case_ids(layout)
    assert default_interpbench_test_case_ids(
        layout,
        require_curated_additional_tracrbench=False,
    ) == ["67", "71"]


def test_default_train_case_ids_can_require_curated_atb_cases(monkeypatch, tmp_path):
    layout = FeatureBankLayout(tmp_path)
    for case_id in ("3", "132"):
        write_feature_bank_manifest(
            layout,
            _manifest_for_case(
                case_id,
                FeatureBankPool.TRAIN_SUPPORT,
                FeatureBankPool.VAL_SUPPORT,
                benchmark="interpbench",
            ),
        )
    monkeypatch.setattr(
        "mi.importance.training.line_graph_experiment.default_staged_structural_case_bank_ids",
        lambda **_kwargs: ["3", "132", "173"],
    )
    monkeypatch.setattr(
        "mi.importance.training.line_graph_experiment.build_staged_structural_program_split_manifest",
        lambda **_kwargs: SimpleNamespace(
            trainval_case_ids=("132",),
            test_case_ids=("3", "173"),
        ),
    )

    with pytest.raises(ValueError, match="missing required full-bank cases"):
        default_train_case_ids(layout)

    assert default_train_case_ids(
        layout,
        require_curated_additional_tracrbench=False,
    ) == ["132"]


def test_complete_case_ids_for_splits_filters_incomplete_manifests(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    write_feature_bank_manifest(
        layout,
        _manifest_for_case(
            "complete",
            FeatureBankPool.VAL_SUPPORT,
            FeatureBankPool.VAL_QUERY,
            FeatureBankPool.VAL_BEHAVIOR,
            FeatureBankPool.TEST_SUPPORT,
            FeatureBankPool.TEST_QUERY,
            FeatureBankPool.TEST_BEHAVIOR,
        ),
    )
    write_feature_bank_manifest(
        layout,
        _manifest_for_case(
            "incomplete",
            FeatureBankPool.VAL_SUPPORT,
            FeatureBankPool.VAL_QUERY,
        ),
    )

    case_ids = complete_case_ids_for_splits(
        layout,
        benchmark="interpbench",
        splits=[LineGraphSplit.VAL, LineGraphSplit.TEST],
    )

    assert case_ids == ["complete"]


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

    with pytest.raises(RuntimeError, match="Requested feature-bank cases are incomplete"):
        select_case_stores(
            layout,
            benchmark="interpbench",
            case_ids=["gpt2_ioi"],
            required_splits=[LineGraphSplit.VAL],
        )


def test_complete_case_ids_for_splits_requires_mib_localization_context(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    write_feature_bank_manifest(
        layout,
        _manifest_for_case(
            "complete",
            FeatureBankPool.TEST_SUPPORT,
            benchmark="mib",
        ),
    )
    write_feature_bank_manifest(
        layout,
        _manifest_for_case(
            "wrong_pool",
            FeatureBankPool.VAL_QUERY,
            benchmark="mib",
        ),
    )

    case_ids = complete_case_ids_for_splits(
        layout,
        benchmark="mib",
        splits=[LineGraphSplit.TEST],
        required_pools=required_mib_eval_feature_bank_pools([LineGraphSplit.TEST]),
    )

    assert case_ids == ["complete"]


def test_select_case_stores_requires_mib_localization_context(tmp_path):
    layout = FeatureBankLayout(tmp_path)
    write_feature_bank_manifest(
        layout,
        _manifest_for_case(
            "llama3_ioi",
            FeatureBankPool.TEST_SUPPORT,
            benchmark="mib",
        ),
    )

    stores = select_case_stores(
        layout,
        benchmark="mib",
        case_ids=["llama3_ioi"],
        required_pools=required_mib_eval_feature_bank_pools([LineGraphSplit.TEST]),
    )

    assert list(stores) == ["llama3_ioi"]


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
            graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=1, num_edges=1),
            shards=(
                FeatureBankShard(
                    pool=FeatureBankPool.VAL_SUPPORT,
                    relative_path="val_support.pt",
                    example_count=1,
                    tensors=(FeatureTensorSpec(key="clean_inputs", shape=(1, 2), dtype="int64"),),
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
    setup = build_line_graph_backend(
        "dagformer",
        hidden_dim=16,
        num_layers=2,
        num_heads=2,
        dropout=0.1,
        top_k=None,
        alignment_input_dim=_feature_attention_input_dim(FEATURE_CREATION_RAW),
    )
    manifest = FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id="3",
        feature_version=DEMO_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(relative_path="graph.pt", num_nodes=1, num_edges=1),
        shards=(),
        metadata=default_line_graph_feature_metadata(
            gradient_family=LineGraphGradientFamily.CLEAN_CORRUPTED,
        ),
    )
    stores = {"3": SimpleNamespace(manifest=manifest)}

    with pytest.raises(ValueError, match="Feature-bank metadata does not match"):
        validate_store_metadata_compatibility(stores, setup=setup)


def test_validate_store_metadata_compatibility_rejects_missing_contract_keys():
    setup = build_line_graph_backend(
        "dagformer",
        hidden_dim=16,
        num_layers=2,
        num_heads=2,
        dropout=0.1,
        top_k=None,
        alignment_input_dim=_feature_attention_input_dim(FEATURE_CREATION_RAW),
    )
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
        match="missing required line-graph feature-contract metadata keys",
    ):
        validate_store_metadata_compatibility(stores, setup=setup)


@pytest.mark.parametrize(
    ("dynamic_payload_format", "is_compatible"),
    [
        (GROUPED_EDGE_COMPONENT_STATES_PAYLOAD_FORMAT, False),
        (GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT, True),
    ],
)
def test_validate_store_metadata_compatibility_for_raw_heterograph_payload(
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
            graph_transformation=GRAPH_TRANSFORMATION_HETEROGRAPH,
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
        metadata=default_line_graph_feature_metadata(
            dynamic_payload_format=dynamic_payload_format,
        ),
    )
    stores = {"3": SimpleNamespace(manifest=manifest)}

    if is_compatible:
        validate_store_metadata_compatibility(stores, setup=setup)
    else:
        with pytest.raises(ValueError, match="Feature-bank metadata does not match"):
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
            graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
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
        metadata=default_line_graph_feature_metadata(
            dynamic_payload_format=GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT,
        ),
    )
    stores = {"3": SimpleNamespace(manifest=manifest)}

    validate_store_metadata_compatibility(stores, setup=setup)


@pytest.mark.parametrize(
    ("metadata", "expected_fragment"),
    [
        (
            default_line_graph_feature_metadata(
                representation_kind=LineGraphRepresentationKind.LIFTED_SVD,
            ),
            "representation_kind",
        ),
        (
            default_line_graph_feature_metadata(
                support_structure=LineGraphSupportStructure.HIERARCHICAL,
            ),
            "support_structure",
        ),
        (
            default_line_graph_feature_metadata(
                position_axis_kind=LineGraphPositionAxisKind.POOLED,
            ),
            "position_axis_kind",
        ),
        (
            default_line_graph_feature_metadata(
                input_boundary_kind=LineGraphInputBoundaryKind.HISTOGRAM,
            ),
            "input_boundary_kind",
        ),
        (
            default_line_graph_feature_metadata(
                path_axis_kind=LineGraphPathAxisKind.EXPLICIT_BANK,
            ),
            "path_axis_kind",
        ),
        (
            default_line_graph_feature_metadata(
                path_schedule_kind="ig_inputs",
            ),
            "path_schedule",
        ),
        (
            default_line_graph_feature_metadata(
                path_schedule_steps=8,
            ),
            "path_steps",
        ),
    ],
)
def test_validate_store_metadata_compatibility_rejects_other_contract_mismatches(
    metadata,
    expected_fragment,
):
    setup = build_line_graph_backend(
        "dagformer",
        hidden_dim=16,
        num_layers=2,
        num_heads=2,
        dropout=0.1,
        top_k=None,
        alignment_input_dim=_feature_attention_input_dim(FEATURE_CREATION_RAW),
    )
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
