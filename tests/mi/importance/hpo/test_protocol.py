from __future__ import annotations

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from config.graph_learning_hpo import (
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS,
    STUDY_MANIFEST,
    enumerate_hpo_configs,
)
from mi.importance.feature_alignment import (
    FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE,
)
from mi.importance.hpo.protocol import (
    assert_line_graph_run_artifacts_reusable,
    line_graph_checkpoint_artifact_matches,
    line_graph_train_metrics_artifact_matches,
    normalize_line_graph_run_hparams,
    resolve_line_graph_hpo_alignment_input_dim,
    resolve_line_graph_hpo_feature_attention_aligner_hparams,
    resolve_line_graph_hpo_feature_attention_max_batch_size,
    resolve_line_graph_hpo_feature_attention_role_dim,
    resolve_line_graph_hpo_modular_selection,
    resolve_line_graph_hpo_support_example_limit,
    validate_line_graph_hpo_selection_metadata,
    validate_line_graph_hpo_selection_row_config,
    validate_line_graph_hpo_study_contract,
)
from mi.importance.modular_pipeline import (
    FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    FEATURE_CREATION_RAW,
    GRAPH_CONNECTIVITY_FULLY_CONNECTED,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
    GRAPH_LEARNING_DAGFORMER,
    GRAPH_LEARNING_DIRGNN,
    GRAPH_REPRESENTATION_LINE_DIGRAPH,
    SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
    ModularPipelineSelection,
    default_modular_pipeline_selection,
    parse_persisted_modular_pipeline_selection,
)
from mi.importance.training.graph_learner import (
    COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD,
    DAGFORMER_OPERATOR_CONTRACT_FIELD,
    DIRGNN_OPERATOR_CONTRACT_FIELD,
    current_component_edge_pipeline_contract,
    current_dagformer_operator_contract,
    current_dirgnn_operator_contract,
)
from scripts.graph_learning_hpo import (
    GROUPED_STRUCTURAL_HPO_PROTOCOL,
)

TEST_SPLIT_IDENTITY_SHA256 = "1" * 64


def _patch_split_record(
    monkeypatch,
    *,
    trainval_case_ids: list[str],
    test_case_ids: list[str],
    held_out_skeleton_ids: list[str],
    split_identity_sha256: str = TEST_SPLIT_IDENTITY_SHA256,
) -> None:
    """Replace the split record with one that contains the given cases."""
    monkeypatch.setattr(
        "mi.importance.hpo.protocol.load_structural_program_split_record",
        lambda: SimpleNamespace(
            trainval_case_ids=tuple(trainval_case_ids),
            test_case_ids=tuple(test_case_ids),
            held_out_skeleton_ids=tuple(held_out_skeleton_ids),
            split_identity_sha256=split_identity_sha256,
        ),
    )


def _protocol_with_defaults(payload: dict[str, object]) -> dict[str, object]:
    modular_selection_payload = payload.get(
        "modular_selection",
        default_modular_pipeline_selection().to_dict(),
    )
    modular_selection = parse_persisted_modular_pipeline_selection(
        modular_selection_payload
        if isinstance(modular_selection_payload, dict)
        else None
    )
    if modular_selection is None:
        modular_selection = default_modular_pipeline_selection()
    feature_attention_defaults: dict[str, object] = (
        {
            "feature_attention_contract": (
                FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE
            ),
            "feature_attention_max_batch_size": 4,
            "feature_attention_role_dim": 16,
            "feature_attention_num_layers": (
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
            ),
            "feature_attention_num_heads": (
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS
            ),
        }
        if modular_selection.feature_alignment == FEATURE_ALIGNMENT_FEATURE_ATTENTION
        else {}
    )
    return {
        **deepcopy(GROUPED_STRUCTURAL_HPO_PROTOCOL),
        "split_identity_sha256": TEST_SPLIT_IDENTITY_SHA256,
        "support_example_limit": 4,
        "validation_example_count": 100,
        "max_steps": 1000,
        "eval_every_steps": 50,
        "patience_evals": 10,
        "early_stopping_min_delta": 0.0,
        "train_support_scope": "support_example_limit",
        "validation_support_scope": "sampled_eval",
        "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
        "graph_connectivity": modular_selection.graph_connectivity,
        "is_graph_agnostic_control": modular_selection.is_graph_agnostic_control,
        "modular_selection": modular_selection.to_dict(),
        **feature_attention_defaults,
        **payload,
    }


def _selection_row_with_protocol(payload: dict[str, object]) -> dict[str, object]:
    protocol = _protocol_with_defaults(payload)
    modular_selection_payload = protocol.get("modular_selection")
    selection = parse_persisted_modular_pipeline_selection(
        modular_selection_payload
        if isinstance(modular_selection_payload, dict)
        else None
    )
    return {
        "backend": "dagformer",
        "is_complete": True,
        "selection_metric_contract_ok": True,
        "selected_score_transform": "identity",
        "selected_sampler": "top_k",
        "support_example_limit": protocol.get("support_example_limit"),
        "config": {"top_k": None},
        "modular_selection": (
            dict(modular_selection_payload)
            if isinstance(modular_selection_payload, dict)
            else modular_selection_payload
        ),
        COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: (
            current_component_edge_pipeline_contract(
                selection,
            )
            if selection is not None
            else None
        ),
        "svd_processing": protocol["svd_processing"],
        "graph_connectivity": protocol["graph_connectivity"],
        "is_graph_agnostic_control": protocol["is_graph_agnostic_control"],
        "svd_rank_semantics": "none",
        "svd_rank_value": None,
        "protocol": protocol,
    }


def _persisted_top_k_selection() -> ModularPipelineSelection:
    """Return a ``ModularPipelineSelection`` with the unsupported top-k truncation alignment."""
    return ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment="top_k_truncation",
        graph_representation=GRAPH_REPRESENTATION_LINE_DIGRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
    )


def _feature_attention_selection() -> ModularPipelineSelection:
    return ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_representation=GRAPH_REPRESENTATION_LINE_DIGRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity="observed_connectivity",
    )


def _write_checkpoint_artifact(
    path,
    *,
    case_ids: list[str],
    hpo_selection: dict[str, object],
):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "backend": "dagformer",
            DAGFORMER_OPERATOR_CONTRACT_FIELD: current_dagformer_operator_contract(),
            "case_ids": list(case_ids),
            "modular_selection": default_modular_pipeline_selection().to_dict(),
            "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
            "graph_connectivity": default_modular_pipeline_selection().graph_connectivity,
            "is_graph_agnostic_control": (
                default_modular_pipeline_selection().is_graph_agnostic_control
            ),
            COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: (
                current_component_edge_pipeline_contract(
                    default_modular_pipeline_selection()
                )
            ),
            "feature_alignment_spec": {
                "alignment_kind": "top_k_truncation",
                "top_k": 8,
                "input_dim": 32,
            },
            "trainer_config": {
                "hpo_selection": dict(hpo_selection),
                "modular_selection": default_modular_pipeline_selection().to_dict(),
                "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
            },
            "state_dict": {},
        },
        path,
    )


def test_validate_hpo_selection_row_rejects_removed_config_before_index_return():
    with pytest.raises(ValueError, match="config.dagformer_tau"):
        validate_line_graph_hpo_selection_row_config(
            {
                "backend": GRAPH_LEARNING_DAGFORMER,
                "config": {"dagformer_tau": 1.0},
            },
            backend=GRAPH_LEARNING_DAGFORMER,
            path="/tmp/selection_summary.json",
        )


def test_validate_hpo_selection_row_accepts_current_dirgnn_config():
    arm = STUDY_MANIFEST.arm("feature_attention_raw_line_dirgnn")
    modular_selection = default_modular_pipeline_selection().to_dict()
    modular_selection["graph_learning"] = GRAPH_LEARNING_DIRGNN
    validate_line_graph_hpo_selection_row_config(
        {
            "backend": GRAPH_LEARNING_DIRGNN,
            "config_idx": 0,
            "config": enumerate_hpo_configs("feature_attention_raw_line_dirgnn")[0],
            "protocol": {
                "search_profile": "full",
                "modular_selection": modular_selection,
                "study": {
                    "manifest_id": STUDY_MANIFEST.manifest_id,
                    "arm_name": arm.name,
                    "operator_contract": STUDY_MANIFEST.operator_contract(arm),
                },
            },
        },
        backend=GRAPH_LEARNING_DIRGNN,
        path="/tmp/selection_summary.json",
    )


def test_validate_line_graph_hpo_selection_row_config_accepts_a_config_unlike_the_grid():
    validate_line_graph_hpo_selection_row_config(
        {
            "backend": "dagformer",
            "config_idx": 0,
            "config": {"hidden_dim": 64, "max_contexts_per_batch": 1, "top_k": 999},
            "protocol": {
                "search_profile": "full",
                "modular_selection": default_modular_pipeline_selection().to_dict(),
            },
        },
        backend="dagformer",
        path="/tmp/selection_summary.json",
    )


def test_validate_line_graph_hpo_selection_row_config_requires_a_config_mapping():
    with pytest.raises(ValueError, match="does not contain a config mapping"):
        validate_line_graph_hpo_selection_row_config(
            {"backend": "dagformer", "config_idx": 0},
            backend="dagformer",
            path="/tmp/selection_summary.json",
        )


def test_validate_line_graph_hpo_selection_row_config_rejects_retired_topk_alignment():
    config = dict(
        enumerate_hpo_configs("feature_attention_raw_component_dagformer_quadratic")[0]
    )
    config["alignment_input_dim"] = 32
    arm = STUDY_MANIFEST.arm(str(config["study_arm_name"]))

    with pytest.raises(ValueError, match="Unsupported feature_alignment"):
        validate_line_graph_hpo_selection_row_config(
            {
                "backend": "dagformer",
                "config_idx": 0,
                "config": config,
                "alignment_input_dim": 32,
                "protocol": {
                    "search_profile": "full",
                    "alignment_input_dim": 32,
                    "modular_selection": _persisted_top_k_selection().to_dict(),
                    "study": {
                        "manifest_id": STUDY_MANIFEST.manifest_id,
                        "arm_name": arm.name,
                        "operator_contract": STUDY_MANIFEST.operator_contract(arm),
                    },
                },
            },
            backend="dagformer",
            path="/tmp/selection_summary.json",
        )


def test_normalize_line_graph_run_hparams_drops_irrelevant_top_k_for_feature_attention():
    normalized = normalize_line_graph_run_hparams(
        {
            "learning_rate": 1e-3,
            "top_k": 16,
            "hidden_dim": 64,
        },
        modular_selection=ModularPipelineSelection(
            feature_creation=default_modular_pipeline_selection().feature_creation,
            feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            graph_representation=default_modular_pipeline_selection().graph_representation,
            graph_learning=default_modular_pipeline_selection().graph_learning,
            graph_connectivity="observed_connectivity",
        ),
    )

    assert normalized["top_k"] is None


@pytest.mark.parametrize(
    ("graph_connectivity", "expected_use_bn"),
    [
        pytest.param(GRAPH_CONNECTIVITY_OBSERVED, True, id="observed"),
        pytest.param(GRAPH_CONNECTIVITY_NO_EDGES, True, id="no-edges"),
        pytest.param(GRAPH_CONNECTIVITY_FULLY_CONNECTED, True, id="fully-connected"),
    ],
)
def test_normalize_line_graph_run_hparams_records_dagformer_batchnorm_policy(
    graph_connectivity: str,
    expected_use_bn: bool,
) -> None:
    normalized = normalize_line_graph_run_hparams(
        {"use_bn": not expected_use_bn},
        modular_selection=ModularPipelineSelection(
            feature_creation=FEATURE_CREATION_RAW,
            feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
            graph_representation=GRAPH_REPRESENTATION_LINE_DIGRAPH,
            graph_learning=GRAPH_LEARNING_DAGFORMER,
            graph_connectivity=graph_connectivity,
        ),
    )

    assert normalized["use_bn"] is expected_use_bn


def test_resolve_line_graph_hpo_modular_selection_reads_protocol_payload():
    selection = resolve_line_graph_hpo_modular_selection(
        {
            "backend": "dagformer",
            "config": {"top_k": 8},
            "protocol": {
                "modular_selection": {
                    "feature_creation": "raw_features",
                    "svd_processing": "no_svd",
                    "feature_alignment": "feature_attention",
                    "graph_representation": "line_digraph",
                    "graph_learning": "dagformer",
                    "graph_connectivity": "observed_connectivity",
                }
            },
        }
    )

    assert selection.to_dict() == {
        "feature_creation": "raw_features",
        "feature_alignment": "feature_attention",
        "graph_representation": "line_digraph",
        "graph_learning": "dagformer",
        "graph_connectivity": "observed_connectivity",
    }
    assert (
        resolve_line_graph_hpo_modular_selection(
            {"protocol": {"modular_selection": selection.to_dict()}}
        ).to_dict()
        == selection.to_dict()
    )


def test_resolve_line_graph_hpo_modular_selection_rejects_missing_metadata():
    with pytest.raises(ValueError, match="missing modular_selection metadata"):
        resolve_line_graph_hpo_modular_selection(
            {
                "backend": "dagformer",
                "config": {"top_k": 8},
            }
        )


def test_resolve_line_graph_hpo_modular_selection_rejects_conflicting_metadata():
    with pytest.raises(ValueError, match="conflicting modular_selection values"):
        resolve_line_graph_hpo_modular_selection(
            {
                "backend": "dagformer",
                "modular_selection": default_modular_pipeline_selection().to_dict(),
                "protocol": {
                    "modular_selection": {
                        "feature_creation": "raw_features",
                        "svd_processing": "no_svd",
                        "feature_alignment": "feature_attention",
                        "graph_representation": "line_digraph",
                        "graph_learning": "dagformer",
                        "graph_connectivity": "observed_connectivity",
                    }
                },
            }
        )


def test_validate_line_graph_hpo_study_contract_requires_protocol_modular_selection():
    feature_attention_selection = _feature_attention_selection()
    with pytest.raises(
        ValueError, match="protocol metadata is missing modular_selection"
    ):
        validate_line_graph_hpo_study_contract(
            selection_row={
                **_selection_row_with_protocol(
                    {
                        "feature_bank_root": "/tmp/fb",
                        "case_ids": ["3"],
                        "full_case_bank_ids": ["3"],
                        "test_case_ids": ["67", "71"],
                        "held_out_skeleton_ids": ["67"],
                        "modular_selection": None,
                        "feature_attention_contract": None,
                    }
                ),
                "backend": "dagformer",
                "modular_selection": feature_attention_selection.to_dict(),
                "full_case_bank_ids": ["3"],
                "test_case_ids": ["67", "71"],
            },
            feature_bank_root="/tmp/fb",
            case_ids=["3"],
            full_case_bank_ids=["3"],
            held_out_case_ids=["67", "71"],
            support_example_limit=4,
            feature_attention_max_batch_size=1,
            feature_attention_num_layers=1,
            feature_attention_num_heads=8,
            surface="test surface",
        )


def test_validate_line_graph_hpo_selection_metadata_requires_graph_connectivity_for_controls():
    selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_representation=GRAPH_REPRESENTATION_LINE_DIGRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity=GRAPH_CONNECTIVITY_NO_EDGES,
    )
    row = _selection_row_with_protocol({"modular_selection": selection.to_dict()})
    del row["protocol"]["graph_connectivity"]

    with pytest.raises(ValueError, match="missing graph_connectivity"):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


def test_validate_line_graph_hpo_selection_metadata_requires_explicit_observed_connectivity():
    row = _selection_row_with_protocol({})
    del row["protocol"]["graph_connectivity"]

    with pytest.raises(ValueError, match="missing graph_connectivity"):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


def test_validate_line_graph_hpo_selection_metadata_requires_row_graph_connectivity():
    row = _selection_row_with_protocol({})
    del row["graph_connectivity"]

    with pytest.raises(
        ValueError, match="selection record metadata is missing graph_connectivity"
    ):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


def test_validate_line_graph_hpo_selection_metadata_rejects_row_graph_connectivity_alias():
    row = _selection_row_with_protocol({})
    row["graph_connectivity"] = "observed"

    with pytest.raises(ValueError, match="selection record graph_connectivity"):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


def test_validate_line_graph_hpo_selection_metadata_requires_row_selection_graph_connectivity():
    row = _selection_row_with_protocol({})
    del row["modular_selection"]["graph_connectivity"]

    with pytest.raises(
        ValueError,
        match="selection record modular_selection metadata is missing graph_connectivity",
    ):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


def test_validate_line_graph_hpo_selection_metadata_requires_protocol_selection_graph_connectivity():
    row = _selection_row_with_protocol({})
    del row["protocol"]["modular_selection"]["graph_connectivity"]

    with pytest.raises(
        ValueError,
        match="protocol modular_selection metadata is missing graph_connectivity",
    ):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


@pytest.mark.parametrize("graph_connectivity", ("", "observed"))
def test_validate_line_graph_hpo_selection_metadata_rejects_noncanonical_row_selection_graph_connectivity(
    graph_connectivity: str,
):
    row = _selection_row_with_protocol({})
    row["modular_selection"]["graph_connectivity"] = graph_connectivity

    with pytest.raises(
        ValueError, match="selection record modular_selection.graph_connectivity"
    ):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


@pytest.mark.parametrize("graph_connectivity", ("", "observed"))
def test_validate_line_graph_hpo_selection_metadata_rejects_noncanonical_protocol_selection_graph_connectivity(
    graph_connectivity: str,
):
    row = _selection_row_with_protocol({})
    row["protocol"]["modular_selection"]["graph_connectivity"] = graph_connectivity

    with pytest.raises(
        ValueError, match="protocol modular_selection.graph_connectivity"
    ):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


def test_validate_line_graph_hpo_selection_metadata_rejects_empty_graph_connectivity():
    row = _selection_row_with_protocol({})
    row["protocol"]["graph_connectivity"] = ""

    with pytest.raises(ValueError, match="graph_connectivity metadata"):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


def test_validate_line_graph_hpo_selection_metadata_requires_explicit_graph_agnostic_flag():
    row = _selection_row_with_protocol({})
    del row["protocol"]["is_graph_agnostic_control"]

    with pytest.raises(ValueError, match="missing is_graph_agnostic_control"):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


def test_validate_line_graph_hpo_selection_metadata_rejects_string_graph_agnostic_flag():
    row = _selection_row_with_protocol({})
    row["protocol"]["is_graph_agnostic_control"] = "false"

    with pytest.raises(ValueError, match="is_graph_agnostic_control metadata"):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


def test_validate_line_graph_hpo_selection_metadata_rejects_retired_topk_alignment():
    row = _selection_row_with_protocol(
        {"modular_selection": _persisted_top_k_selection().to_dict()}
    )
    row["alignment_input_dim"] = 32
    row["config"] = {"alignment_input_dim": 32}
    row["protocol"]["alignment_input_dim"] = 32

    with pytest.raises(ValueError, match="Unsupported feature_alignment"):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


def test_validate_line_graph_hpo_selection_metadata_rejects_nondefault_validation_count():
    row = _selection_row_with_protocol({"validation_example_count": 101})

    with pytest.raises(ValueError, match="validation_example_count"):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


def test_validate_line_graph_hpo_selection_metadata_rejects_top_level_validation_count_drift():
    row = _selection_row_with_protocol({})
    row["validation_example_count"] = 101

    with pytest.raises(ValueError, match="validation_example_count disagrees"):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


def test_validate_line_graph_hpo_selection_metadata_accepts_default_row():
    validate_line_graph_hpo_selection_metadata(
        _selection_row_with_protocol({}),
        surface="test surface",
    )


def test_validate_line_graph_hpo_selection_metadata_rejects_prior_auroc_identity():
    row = _selection_row_with_protocol({})
    row["protocol"]["validation_metric_spec"]["evaluation_spec_sha256"] = (
        "9fdbe694d125481b602a1c305b1fcc1ff7d3080ab4d8a6f2e047c71b5aada3aa"
    )

    with pytest.raises(ValueError, match="validation_metric_spec"):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


def test_validate_line_graph_hpo_selection_metadata_rejects_unknown_auroc_identity():
    row = _selection_row_with_protocol({})
    row["protocol"]["validation_metric_spec"]["evaluation_spec_sha256"] = "0" * 64

    with pytest.raises(ValueError, match="AUROC on InterpBench's promoted edges"):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        pytest.param("version", 12.0, id="floating-version"),
        pytest.param("max_steps", True, id="boolean-max-steps"),
        pytest.param("eval_every_steps", "50", id="string-cadence"),
        pytest.param("patience_evals", 10.5, id="fractional-patience"),
        pytest.param(
            "early_stopping_min_delta",
            float("inf"),
            id="nonfinite-min-delta",
        ),
    ],
)
def test_validate_line_graph_hpo_selection_metadata_reuses_literal_protocol_validator(
    field_name,
    invalid_value,
):
    row = _selection_row_with_protocol({})
    row["protocol"][field_name] = invalid_value

    with pytest.raises(ValueError, match="grouped cross-validation protocol metadata"):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


def test_validate_line_graph_hpo_selection_metadata_rejects_missing_min_delta():
    row = _selection_row_with_protocol({})
    row["protocol"].pop("early_stopping_min_delta")

    with pytest.raises(ValueError, match="early_stopping_min_delta"):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


def test_validate_line_graph_hpo_selection_metadata_rejects_rank_value_on_rank_free_row():
    # Raw features have no SVD rank.
    row = _selection_row_with_protocol({})
    assert row["svd_rank_semantics"] == "none"
    row["svd_rank_value"] = 8

    with pytest.raises(ValueError, match="svd_rank_value must be null"):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


def test_validate_line_graph_hpo_selection_metadata_rejects_mismatched_rank_semantics():
    row = _selection_row_with_protocol({})
    row["svd_rank_semantics"] = "top_k"

    with pytest.raises(
        ValueError,
        match="svd_rank_semantics disagrees with the record modular_selection",
    ):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


def test_validate_line_graph_hpo_selection_metadata_requires_explicit_svd_rank_value_key():
    # Records with raw features must include svd_rank_value=None.
    row = _selection_row_with_protocol(
        {"modular_selection": _feature_attention_selection().to_dict()}
    )
    assert row["svd_rank_value"] is None
    del row["svd_rank_value"]

    with pytest.raises(ValueError, match="missing svd_rank_value"):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


def test_resolve_line_graph_hpo_alignment_input_dim_reads_strict_value():
    assert (
        resolve_line_graph_hpo_alignment_input_dim(
            {
                "backend": "dagformer",
                "alignment_input_dim": 16,
                "config": {"alignment_input_dim": 16},
                "protocol": {"alignment_input_dim": 16},
            }
        )
        == 16
    )


def test_resolve_line_graph_hpo_support_example_limit_uses_hpo_protocol_value():
    assert (
        resolve_line_graph_hpo_support_example_limit(
            selection_row={
                "backend": "dagformer",
                "support_example_limit": 4,
                "protocol": {"support_example_limit": 4},
            },
            cli_support_example_limit=0,
            surface="test surface",
        )
        == 4
    )


def test_resolve_line_graph_hpo_support_example_limit_rejects_cli_mismatch():
    with pytest.raises(ValueError, match="support_example_limit does not match"):
        resolve_line_graph_hpo_support_example_limit(
            selection_row={
                "backend": "dagformer",
                "protocol": {"support_example_limit": 4},
            },
            cli_support_example_limit=8,
            surface="test surface",
        )


def test_resolve_line_graph_hpo_feature_attention_batch_size_uses_hpo_protocol_value():
    assert (
        resolve_line_graph_hpo_feature_attention_max_batch_size(
            selection_row=_selection_row_with_protocol(
                {
                    "modular_selection": _feature_attention_selection().to_dict(),
                    "feature_attention_max_batch_size": 4,
                }
            ),
            cli_feature_attention_max_batch_size=0,
            surface="test surface",
        )
        == 4
    )


def test_resolve_line_graph_hpo_feature_attention_batch_size_rejects_cli_mismatch():
    with pytest.raises(
        ValueError, match="feature_attention_max_batch_size does not match"
    ):
        resolve_line_graph_hpo_feature_attention_max_batch_size(
            selection_row=_selection_row_with_protocol(
                {
                    "modular_selection": _feature_attention_selection().to_dict(),
                    "feature_attention_max_batch_size": 4,
                }
            ),
            cli_feature_attention_max_batch_size=8,
            surface="test surface",
        )


def test_resolve_line_graph_hpo_feature_attention_aligner_hparams_uses_hpo_protocol_values():
    assert resolve_line_graph_hpo_feature_attention_aligner_hparams(
        selection_row={
            "backend": "dagformer",
            "feature_attention_num_layers": (
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
            ),
            "feature_attention_num_heads": (
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS
            ),
            "protocol": {
                "modular_selection": _feature_attention_selection().to_dict(),
                "feature_attention_num_layers": (
                    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
                ),
                "feature_attention_num_heads": (
                    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS
                ),
            },
        },
        cli_feature_attention_num_layers=None,
        cli_feature_attention_num_heads=None,
        surface="test surface",
    ) == (
        LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS,
        LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS,
    )


def test_resolve_line_graph_hpo_feature_attention_role_dim_requires_hpo_value():
    with pytest.raises(ValueError, match="missing feature_attention_role_dim"):
        resolve_line_graph_hpo_feature_attention_role_dim(
            {
                "backend": "dagformer",
                "protocol": {
                    "modular_selection": _feature_attention_selection().to_dict(),
                },
            }
        )


def test_resolve_line_graph_hpo_feature_attention_role_dim_reads_protocol_value():
    assert (
        resolve_line_graph_hpo_feature_attention_role_dim(
            {
                "backend": "dagformer",
                "config": {"feature_attention_role_dim": 16},
                "protocol": {
                    "modular_selection": _feature_attention_selection().to_dict(),
                    "feature_attention_role_dim": 16,
                },
            }
        )
        == 16
    )


def test_resolve_line_graph_hpo_feature_attention_aligner_hparams_rejects_cli_mismatch():
    with pytest.raises(ValueError, match="feature_attention_num_heads does not match"):
        resolve_line_graph_hpo_feature_attention_aligner_hparams(
            selection_row={
                "backend": "dagformer",
                "protocol": {
                    "modular_selection": _feature_attention_selection().to_dict(),
                    "feature_attention_num_layers": (
                        LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
                    ),
                    "feature_attention_num_heads": (
                        LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS
                    ),
                },
            },
            cli_feature_attention_num_layers=(
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
            ),
            cli_feature_attention_num_heads=4,
            surface="test surface",
        )


def test_resolve_line_graph_hpo_feature_attention_aligner_hparams_rejects_missing_hpo_values():
    with pytest.raises(
        ValueError, match="missing explicit feature_attention_num_layers"
    ):
        resolve_line_graph_hpo_feature_attention_aligner_hparams(
            selection_row={
                "backend": "dagformer",
                "protocol": {
                    "modular_selection": _feature_attention_selection().to_dict(),
                },
            },
            cli_feature_attention_num_layers=None,
            cli_feature_attention_num_heads=None,
            surface="test surface",
        )


def test_validate_line_graph_hpo_study_contract_rejects_case_bank_drift():
    with pytest.raises(ValueError, match="case_ids do not match"):
        validate_line_graph_hpo_study_contract(
            selection_row={
                **_selection_row_with_protocol(
                    {
                        "feature_bank_root": "/tmp/fb",
                        "case_ids": ["3", "4"],
                        "full_case_bank_ids": ["3", "4"],
                        "test_case_ids": ["67", "71"],
                        "held_out_skeleton_ids": ["67"],
                    }
                ),
                "backend": "dagformer",
                "full_case_bank_ids": ["3", "4"],
                "test_case_ids": ["67", "71"],
            },
            feature_bank_root="/tmp/fb",
            case_ids=["3"],
            full_case_bank_ids=["3"],
            held_out_case_ids=["67", "71"],
            support_example_limit=4,
            feature_attention_max_batch_size=4,
            feature_attention_role_dim=16,
            feature_attention_num_layers=(
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
            ),
            feature_attention_num_heads=(
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS
            ),
            surface="test surface",
        )


def test_validate_line_graph_hpo_study_contract_accepts_matching_study(monkeypatch):
    _patch_split_record(
        monkeypatch,
        trainval_case_ids=["3"],
        test_case_ids=["67", "71"],
        held_out_skeleton_ids=["67"],
    )

    validate_line_graph_hpo_study_contract(
        selection_row={
            **_selection_row_with_protocol(
                {
                    "feature_bank_root": "/tmp/fb",
                    "case_ids": ["3"],
                    "full_case_bank_ids": ["3"],
                    "test_case_ids": ["67", "71"],
                    "held_out_skeleton_ids": ["67"],
                }
            ),
            "backend": "dagformer",
            "full_case_bank_ids": ["3"],
            "test_case_ids": ["67", "71"],
        },
        feature_bank_root="/tmp/fb",
        case_ids=["3"],
        full_case_bank_ids=["3"],
        held_out_case_ids=["67", "71"],
        support_example_limit=4,
        feature_attention_max_batch_size=4,
        feature_attention_role_dim=16,
        feature_attention_num_layers=(
            LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
        ),
        feature_attention_num_heads=(LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS),
        surface="test surface",
    )


def test_validate_line_graph_hpo_study_contract_rejects_held_out_skeleton_drift(
    monkeypatch,
):
    _patch_split_record(
        monkeypatch,
        trainval_case_ids=["3"],
        test_case_ids=["67", "71"],
        held_out_skeleton_ids=["68"],
    )

    with pytest.raises(ValueError, match="held-out skeletons differ"):
        validate_line_graph_hpo_study_contract(
            selection_row={
                **_selection_row_with_protocol(
                    {
                        "feature_bank_root": "/tmp/fb",
                        "case_ids": ["3"],
                        "full_case_bank_ids": ["3"],
                        "test_case_ids": ["67", "71"],
                        "held_out_skeleton_ids": ["67"],
                    }
                ),
                "backend": "dagformer",
                "full_case_bank_ids": ["3"],
                "test_case_ids": ["67", "71"],
            },
            feature_bank_root="/tmp/fb",
            case_ids=["3"],
            full_case_bank_ids=["3"],
            held_out_case_ids=["67", "71"],
            support_example_limit=4,
            feature_attention_max_batch_size=4,
            feature_attention_role_dim=16,
            feature_attention_num_layers=(
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
            ),
            feature_attention_num_heads=(
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS
            ),
            surface="test surface",
        )


def test_validate_line_graph_hpo_study_contract_rejects_split_identity_drift(
    monkeypatch,
):
    _patch_split_record(
        monkeypatch,
        trainval_case_ids=["3"],
        test_case_ids=["67", "71"],
        held_out_skeleton_ids=["67"],
        split_identity_sha256="2" * 64,
    )

    with pytest.raises(ValueError, match="split_identity_sha256 differs"):
        validate_line_graph_hpo_study_contract(
            selection_row={
                **_selection_row_with_protocol(
                    {
                        "feature_bank_root": "/tmp/fb",
                        "case_ids": ["3"],
                        "full_case_bank_ids": ["3"],
                        "test_case_ids": ["67", "71"],
                        "held_out_skeleton_ids": ["67"],
                    }
                ),
                "backend": "dagformer",
                "full_case_bank_ids": ["3"],
                "test_case_ids": ["67", "71"],
            },
            feature_bank_root="/tmp/fb",
            case_ids=["3"],
            full_case_bank_ids=["3"],
            held_out_case_ids=["67", "71"],
            support_example_limit=4,
            feature_attention_max_batch_size=4,
            feature_attention_role_dim=16,
            feature_attention_num_layers=(
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
            ),
            feature_attention_num_heads=(
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS
            ),
            surface="test surface",
        )


def test_validate_line_graph_hpo_study_contract_rejects_case_inventory_disagreement_between_row_and_protocol():
    with pytest.raises(
        ValueError, match="recorded cross-validation case list disagrees"
    ):
        validate_line_graph_hpo_study_contract(
            selection_row={
                **_selection_row_with_protocol(
                    {
                        "feature_bank_root": "/tmp/fb",
                        "case_ids": ["3", "4"],
                        "full_case_bank_ids": ["3", "4"],
                        "test_case_ids": ["67", "71"],
                        "held_out_skeleton_ids": ["67"],
                    }
                ),
                "backend": "dagformer",
                "case_ids": ["3"],
                "full_case_bank_ids": ["3", "4"],
                "test_case_ids": ["67", "71"],
            },
            feature_bank_root="/tmp/fb",
            case_ids=["3", "4"],
            full_case_bank_ids=["3", "4"],
            held_out_case_ids=["67", "71"],
            support_example_limit=4,
            feature_attention_max_batch_size=4,
            feature_attention_role_dim=16,
            feature_attention_num_layers=(
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
            ),
            feature_attention_num_heads=(
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS
            ),
            surface="test surface",
        )


def test_validate_line_graph_hpo_study_contract_rejects_full_bank_inventory_drift():
    with pytest.raises(ValueError, match="full_case_bank_ids do not match"):
        validate_line_graph_hpo_study_contract(
            selection_row={
                **_selection_row_with_protocol(
                    {
                        "feature_bank_root": "/tmp/fb",
                        "case_ids": ["3"],
                        "full_case_bank_ids": ["3", "4"],
                        "test_case_ids": ["67", "71"],
                        "held_out_skeleton_ids": ["67"],
                    }
                ),
                "backend": "dagformer",
                "full_case_bank_ids": ["3", "4"],
                "test_case_ids": ["67", "71"],
            },
            feature_bank_root="/tmp/fb",
            case_ids=["3"],
            full_case_bank_ids=["3"],
            held_out_case_ids=["67", "71"],
            support_example_limit=4,
            feature_attention_max_batch_size=4,
            feature_attention_role_dim=16,
            feature_attention_num_layers=(
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
            ),
            feature_attention_num_heads=(
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS
            ),
            surface="test surface",
        )


def test_validate_line_graph_hpo_study_contract_rejects_held_out_inventory_drift(
    monkeypatch,
):
    _patch_split_record(
        monkeypatch,
        trainval_case_ids=["3"],
        test_case_ids=["67", "71"],
        held_out_skeleton_ids=["67"],
    )
    with pytest.raises(ValueError, match="held-out cases differ"):
        validate_line_graph_hpo_study_contract(
            selection_row={
                **_selection_row_with_protocol(
                    {
                        "feature_bank_root": "/tmp/fb",
                        "case_ids": ["3"],
                        "full_case_bank_ids": ["3"],
                        "test_case_ids": ["67"],
                        "held_out_skeleton_ids": ["67"],
                    }
                ),
                "backend": "dagformer",
                "full_case_bank_ids": ["3"],
                "test_case_ids": ["67"],
            },
            feature_bank_root="/tmp/fb",
            case_ids=["3"],
            full_case_bank_ids=["3"],
            held_out_case_ids=["67", "71"],
            support_example_limit=4,
            feature_attention_max_batch_size=4,
            feature_attention_role_dim=16,
            feature_attention_num_layers=(
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
            ),
            feature_attention_num_heads=(
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS
            ),
            surface="test surface",
        )


def test_validate_line_graph_hpo_study_contract_rejects_missing_support_limit():
    with pytest.raises(ValueError, match="missing support_example_limit"):
        validate_line_graph_hpo_study_contract(
            selection_row={
                **_selection_row_with_protocol(
                    {
                        "feature_bank_root": "/tmp/fb",
                        "case_ids": ["3"],
                        "full_case_bank_ids": ["3"],
                        "test_case_ids": ["67", "71"],
                        "support_example_limit": None,
                        "held_out_skeleton_ids": ["67"],
                    }
                ),
                "backend": "dagformer",
                "full_case_bank_ids": ["3"],
                "test_case_ids": ["67", "71"],
            },
            feature_bank_root="/tmp/fb",
            case_ids=["3"],
            full_case_bank_ids=["3"],
            held_out_case_ids=["67", "71"],
            support_example_limit=4,
            feature_attention_max_batch_size=4,
            feature_attention_role_dim=16,
            feature_attention_num_layers=(
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
            ),
            feature_attention_num_heads=(
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS
            ),
            surface="test surface",
        )


def test_validate_line_graph_hpo_study_contract_rejects_protocol_metadata_drift():
    with pytest.raises(ValueError, match="grouped cross-validation protocol metadata"):
        validate_line_graph_hpo_study_contract(
            selection_row={
                "backend": "dagformer",
                "full_case_bank_ids": ["3"],
                "test_case_ids": ["67", "71"],
                "protocol": {
                    "name": "grouped_exact_class_cv",
                    "version": 5,
                    "benchmark": "interpbench",
                    "split_relation": "exact_class_only",
                    "heldout_test": "legacy_exact_class_subset",
                    "feature_bank_root": "/tmp/fb",
                    "case_ids": ["3"],
                    "full_case_bank_ids": ["3"],
                    "test_case_ids": ["67", "71"],
                    "held_out_skeleton_ids": ["67"],
                },
            },
            feature_bank_root="/tmp/fb",
            case_ids=["3"],
            full_case_bank_ids=["3"],
            held_out_case_ids=["67", "71"],
            support_example_limit=4,
            feature_attention_max_batch_size=4,
            feature_attention_role_dim=16,
            feature_attention_num_layers=(
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS
            ),
            feature_attention_num_heads=(
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS
            ),
            surface="test surface",
        )


def test_line_graph_train_metrics_artifact_matches_requires_graph_connectivity(
    tmp_path,
):
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "case_ids": ["3"],
                "modular_selection": default_modular_pipeline_selection().to_dict(),
                "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
                "graph_connectivity": default_modular_pipeline_selection().graph_connectivity,
                "is_graph_agnostic_control": (
                    default_modular_pipeline_selection().is_graph_agnostic_control
                ),
                COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: (
                    current_component_edge_pipeline_contract(
                        default_modular_pipeline_selection()
                    )
                ),
                DAGFORMER_OPERATOR_CONTRACT_FIELD: (
                    current_dagformer_operator_contract()
                ),
                "feature_alignment_spec": {
                    "alignment_kind": "top_k_truncation",
                    "top_k": 8,
                    "input_dim": 32,
                },
                "trainer_config": {
                    "hpo_selection": {"backend": "dagformer"},
                    "modular_selection": default_modular_pipeline_selection().to_dict(),
                    "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
                },
            }
        )
        + "\n"
    )

    assert line_graph_train_metrics_artifact_matches(
        metrics_path,
        backend="dagformer",
        case_ids=["3"],
        modular_selection=default_modular_pipeline_selection().to_dict(),
        feature_alignment_spec={
            "alignment_kind": "top_k_truncation",
            "top_k": 8,
            "input_dim": 32,
        },
        hpo_selection={"backend": "dagformer"},
    )
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    payload.pop("graph_connectivity")
    metrics_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    assert not line_graph_train_metrics_artifact_matches(
        metrics_path,
        backend="dagformer",
        case_ids=["3"],
        modular_selection=default_modular_pipeline_selection().to_dict(),
        feature_alignment_spec={
            "alignment_kind": "top_k_truncation",
            "top_k": 8,
            "input_dim": 32,
        },
        hpo_selection={"backend": "dagformer"},
    )


def test_line_graph_train_metrics_artifact_matches_rejects_stale_trainer_modular_selection(
    tmp_path,
):
    metrics_path = tmp_path / "metrics.json"
    payload = {
        "backend": "dagformer",
        "case_ids": ["3"],
        "modular_selection": default_modular_pipeline_selection().to_dict(),
        "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
        "graph_connectivity": default_modular_pipeline_selection().graph_connectivity,
        "is_graph_agnostic_control": (
            default_modular_pipeline_selection().is_graph_agnostic_control
        ),
        COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: (
            current_component_edge_pipeline_contract(
                default_modular_pipeline_selection()
            )
        ),
        DAGFORMER_OPERATOR_CONTRACT_FIELD: current_dagformer_operator_contract(),
        "feature_alignment_spec": {
            "alignment_kind": "top_k_truncation",
            "top_k": 8,
            "input_dim": 32,
        },
        "trainer_config": {
            "hpo_selection": {"backend": "dagformer"},
            "modular_selection": default_modular_pipeline_selection().to_dict(),
            "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
        },
    }
    metrics_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    assert line_graph_train_metrics_artifact_matches(
        metrics_path,
        backend="dagformer",
        case_ids=["3"],
        modular_selection=default_modular_pipeline_selection().to_dict(),
        feature_alignment_spec={
            "alignment_kind": "top_k_truncation",
            "top_k": 8,
            "input_dim": 32,
        },
        hpo_selection={"backend": "dagformer"},
    )
    payload["trainer_config"]["modular_selection"].pop("graph_connectivity")
    metrics_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    assert not line_graph_train_metrics_artifact_matches(
        metrics_path,
        backend="dagformer",
        case_ids=["3"],
        modular_selection=default_modular_pipeline_selection().to_dict(),
        feature_alignment_spec={
            "alignment_kind": "top_k_truncation",
            "top_k": 8,
            "input_dim": 32,
        },
        hpo_selection={"backend": "dagformer"},
    )
    mismatched_selection = default_modular_pipeline_selection().to_dict()
    mismatched_selection["graph_connectivity"] = "no_edges"
    payload["trainer_config"]["modular_selection"] = mismatched_selection
    metrics_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    assert not line_graph_train_metrics_artifact_matches(
        metrics_path,
        backend="dagformer",
        case_ids=["3"],
        modular_selection=default_modular_pipeline_selection().to_dict(),
        feature_alignment_spec={
            "alignment_kind": "top_k_truncation",
            "top_k": 8,
            "input_dim": 32,
        },
        hpo_selection={"backend": "dagformer"},
    )


def test_line_graph_checkpoint_artifact_matches_requires_graph_connectivity(tmp_path):
    checkpoint_path = tmp_path / "line_graph_dagformer.pt"
    _write_checkpoint_artifact(
        checkpoint_path,
        case_ids=["3"],
        hpo_selection={"backend": "dagformer"},
    )

    assert line_graph_checkpoint_artifact_matches(
        checkpoint_path,
        backend="dagformer",
        case_ids=["3"],
        modular_selection=default_modular_pipeline_selection().to_dict(),
        feature_alignment_spec={
            "alignment_kind": "top_k_truncation",
            "top_k": 8,
            "input_dim": 32,
        },
        hpo_selection={"backend": "dagformer"},
    )
    checkpoint_payload = torch.load(checkpoint_path, map_location="cpu")
    checkpoint_payload.pop("graph_connectivity")
    torch.save(checkpoint_payload, checkpoint_path)
    assert not line_graph_checkpoint_artifact_matches(
        checkpoint_path,
        backend="dagformer",
        case_ids=["3"],
        modular_selection=default_modular_pipeline_selection().to_dict(),
        feature_alignment_spec={
            "alignment_kind": "top_k_truncation",
            "top_k": 8,
            "input_dim": 32,
        },
        hpo_selection={"backend": "dagformer"},
    )


def test_checkpoint_reuse_rejects_equal_stale_nested_hpo_config(tmp_path):
    checkpoint_path = tmp_path / "line_graph_dagformer.pt"
    stale_selection = {
        "backend": "dagformer",
        "config": {"dagformer_tau": 1.0},
    }
    _write_checkpoint_artifact(
        checkpoint_path,
        case_ids=["3"],
        hpo_selection=stale_selection,
    )

    assert not line_graph_checkpoint_artifact_matches(
        checkpoint_path,
        backend="dagformer",
        case_ids=["3"],
        modular_selection=default_modular_pipeline_selection().to_dict(),
        feature_alignment_spec={
            "alignment_kind": "top_k_truncation",
            "top_k": 8,
            "input_dim": 32,
        },
        hpo_selection=stale_selection,
    )


def test_line_graph_checkpoint_artifact_matches_dirgnn_operator_contract(tmp_path):
    checkpoint_path = tmp_path / "line_graph_dirgnn.pt"
    selection_payload = default_modular_pipeline_selection().to_dict()
    selection_payload["graph_learning"] = GRAPH_LEARNING_DIRGNN
    selection = parse_persisted_modular_pipeline_selection(selection_payload)
    assert selection is not None
    payload = {
        "backend": GRAPH_LEARNING_DIRGNN,
        "case_ids": ["3"],
        "modular_selection": selection.to_dict(),
        "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
        "graph_connectivity": selection.graph_connectivity,
        "is_graph_agnostic_control": selection.is_graph_agnostic_control,
        "feature_alignment_spec": None,
        DIRGNN_OPERATOR_CONTRACT_FIELD: current_dirgnn_operator_contract(),
        COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: (
            current_component_edge_pipeline_contract(selection)
        ),
        "state_dict": {},
    }

    def _matches() -> bool:
        return line_graph_checkpoint_artifact_matches(
            checkpoint_path,
            backend=GRAPH_LEARNING_DIRGNN,
            case_ids=["3"],
            modular_selection=selection.to_dict(),
        )

    torch.save(payload, checkpoint_path)
    assert _matches()

    for field_name, invalid_value in (
        ("operator_contract_version", 2),
        ("torch_geometric_version", "0.0.0"),
        ("aggregation", "mean"),
    ):
        payload[DIRGNN_OPERATOR_CONTRACT_FIELD] = current_dirgnn_operator_contract()
        payload[DIRGNN_OPERATOR_CONTRACT_FIELD][field_name] = invalid_value
        torch.save(payload, checkpoint_path)
        assert not _matches()


def test_line_graph_checkpoint_artifact_matches_rejects_stale_trainer_modular_selection(
    tmp_path,
):
    checkpoint_path = tmp_path / "line_graph_dagformer.pt"
    _write_checkpoint_artifact(
        checkpoint_path,
        case_ids=["3"],
        hpo_selection={"backend": "dagformer"},
    )

    assert line_graph_checkpoint_artifact_matches(
        checkpoint_path,
        backend="dagformer",
        case_ids=["3"],
        modular_selection=default_modular_pipeline_selection().to_dict(),
        feature_alignment_spec={
            "alignment_kind": "top_k_truncation",
            "top_k": 8,
            "input_dim": 32,
        },
        hpo_selection={"backend": "dagformer"},
    )
    checkpoint_payload = torch.load(checkpoint_path, map_location="cpu")
    checkpoint_payload["trainer_config"]["modular_selection"].pop("graph_connectivity")
    torch.save(checkpoint_payload, checkpoint_path)
    assert not line_graph_checkpoint_artifact_matches(
        checkpoint_path,
        backend="dagformer",
        case_ids=["3"],
        modular_selection=default_modular_pipeline_selection().to_dict(),
        feature_alignment_spec={
            "alignment_kind": "top_k_truncation",
            "top_k": 8,
            "input_dim": 32,
        },
        hpo_selection={"backend": "dagformer"},
    )
    checkpoint_payload = torch.load(checkpoint_path, map_location="cpu")
    mismatched_selection = default_modular_pipeline_selection().to_dict()
    mismatched_selection["graph_connectivity"] = "no_edges"
    checkpoint_payload["trainer_config"]["modular_selection"] = mismatched_selection
    torch.save(checkpoint_payload, checkpoint_path)
    assert not line_graph_checkpoint_artifact_matches(
        checkpoint_path,
        backend="dagformer",
        case_ids=["3"],
        modular_selection=default_modular_pipeline_selection().to_dict(),
        feature_alignment_spec={
            "alignment_kind": "top_k_truncation",
            "top_k": 8,
            "input_dim": 32,
        },
        hpo_selection={"backend": "dagformer"},
    )


def test_assert_line_graph_run_artifacts_reusable_rejects_mismatched_existing_metrics(
    tmp_path,
):
    checkpoint_path = tmp_path / "line_graph_dagformer.pt"
    metrics_path = tmp_path / "line_graph_dagformer_metrics.json"
    _write_checkpoint_artifact(
        checkpoint_path,
        case_ids=["wrong"],
        hpo_selection={"backend": "dagformer"},
    )
    metrics_path.write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "case_ids": ["wrong"],
                "modular_selection": default_modular_pipeline_selection().to_dict(),
                "graph_connectivity": default_modular_pipeline_selection().graph_connectivity,
                "is_graph_agnostic_control": (
                    default_modular_pipeline_selection().is_graph_agnostic_control
                ),
                "feature_alignment_spec": {
                    "alignment_kind": "top_k_truncation",
                    "top_k": 8,
                    "input_dim": 32,
                },
                "trainer_config": {
                    "hpo_selection": {"backend": "dagformer"},
                },
            }
        )
        + "\n"
    )

    with pytest.raises(
        ValueError, match="refuses to overwrite mismatched existing run files"
    ):
        assert_line_graph_run_artifacts_reusable(
            checkpoint_path=checkpoint_path,
            metrics_path=metrics_path,
            backend="dagformer",
            case_ids=["3"],
            modular_selection=default_modular_pipeline_selection().to_dict(),
            feature_alignment_spec={
                "alignment_kind": "top_k_truncation",
                "top_k": 16,
                "input_dim": 64,
            },
            hpo_selection={"backend": "dagformer"},
            surface="test surface",
        )


def test_assert_line_graph_run_artifacts_reusable_rejects_partial_run_pair(tmp_path):
    checkpoint_path = tmp_path / "line_graph_dagformer.pt"
    metrics_path = tmp_path / "line_graph_dagformer_metrics.json"
    checkpoint_path.write_text("checkpoint", encoding="utf-8")

    with pytest.raises(ValueError, match="incomplete set of run files"):
        assert_line_graph_run_artifacts_reusable(
            checkpoint_path=checkpoint_path,
            metrics_path=metrics_path,
            backend="dagformer",
            case_ids=["3"],
            modular_selection=default_modular_pipeline_selection().to_dict(),
            feature_alignment_spec={
                "alignment_kind": "top_k_truncation",
                "top_k": 8,
                "input_dim": 32,
            },
            hpo_selection={"backend": "dagformer"},
            surface="test surface",
        )


def test_assert_line_graph_run_artifacts_reusable_rejects_mismatched_existing_trainer_contract(
    tmp_path,
):
    checkpoint_path = tmp_path / "line_graph_dagformer.pt"
    metrics_path = tmp_path / "line_graph_dagformer_metrics.json"
    trainer_config = {
        "seed": 0,
        "resolved_max_steps": 128,
        "resolved_hparams": {"learning_rate": 1e-3, "top_k": 8},
        "alignment_input_dim": 32,
        "hpo_selection": {"backend": "dagformer"},
        "modular_selection": default_modular_pipeline_selection().to_dict(),
        "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
    }
    _write_checkpoint_artifact(
        checkpoint_path,
        case_ids=["3"],
        hpo_selection={"backend": "dagformer"},
    )
    checkpoint_payload = torch.load(checkpoint_path, map_location="cpu")
    checkpoint_payload["trainer_config"] = trainer_config
    torch.save(checkpoint_payload, checkpoint_path)
    metrics_path.write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "case_ids": ["3"],
                "modular_selection": default_modular_pipeline_selection().to_dict(),
                "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
                "graph_connectivity": default_modular_pipeline_selection().graph_connectivity,
                "is_graph_agnostic_control": (
                    default_modular_pipeline_selection().is_graph_agnostic_control
                ),
                COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: (
                    current_component_edge_pipeline_contract(
                        default_modular_pipeline_selection()
                    )
                ),
                "feature_alignment_spec": {
                    "alignment_kind": "top_k_truncation",
                    "top_k": 8,
                    "input_dim": 32,
                },
                "trainer_config": trainer_config,
            }
        )
        + "\n"
    )

    with pytest.raises(
        ValueError, match="refuses to overwrite mismatched existing run files"
    ):
        assert_line_graph_run_artifacts_reusable(
            checkpoint_path=checkpoint_path,
            metrics_path=metrics_path,
            backend="dagformer",
            case_ids=["3"],
            modular_selection=default_modular_pipeline_selection().to_dict(),
            feature_alignment_spec={
                "alignment_kind": "top_k_truncation",
                "top_k": 8,
                "input_dim": 32,
            },
            hpo_selection={"backend": "dagformer"},
            trainer_contract={
                "seed": 1,
                "resolved_max_steps": 128,
                "resolved_hparams": {"learning_rate": 1e-3, "top_k": 8},
                "alignment_input_dim": 32,
            },
            surface="test surface",
        )
