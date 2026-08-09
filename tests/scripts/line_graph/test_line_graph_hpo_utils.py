from __future__ import annotations

import copy
import json
import subprocess
from types import SimpleNamespace

import pytest
import torch

from config.line_graph_hpo import (
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS,
    get_line_graph_hpo_config,
)
from mi.artifact_lock import build_artifact_lock_payload, write_artifact_lock
from mi.importance.feature_alignment import (
    FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE,
)
from mi.importance.modular_pipeline import (
    FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    FEATURE_ALIGNMENT_TOP_K,
    FEATURE_CREATION_RAW,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
    GRAPH_LEARNING_DAGFORMER,
    GRAPH_LEARNING_DIRGNN,
    GRAPH_TRANSFORMATION_HETEROGRAPH,
    GRAPH_TRANSFORMATION_LINE_DIGRAPH,
    SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
    ModularPipelineSelection,
    default_modular_pipeline_selection,
    modular_pipeline_selection_from_mapping,
)
from mi.importance.training.line_graph_experiment import (
    COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD,
    DIRGNN_OPERATOR_CONTRACT_FIELD,
    current_component_edge_pipeline_contract,
    current_dirgnn_operator_contract,
)
from scripts.line_graph.line_graph_grid_search import (
    GROUPED_STRUCTURAL_HPO_PROTOCOL,
)
from scripts.line_graph.line_graph_hpo_utils import (
    LINE_GRAPH_HPO_OVERRIDE_KEYS,
    SVD_RANK_SEMANTICS_NONE,
    _runtime_feature_identity_matches_parent_data_contract,
    apply_line_graph_hpo_overrides,
    assert_line_graph_run_artifacts_reusable,
    extract_line_graph_run_hparams,
    line_graph_checkpoint_artifact_matches,
    line_graph_hpo_summary_backends,
    line_graph_hpo_selection_modular_selection_dict,
    line_graph_train_metrics_artifact_matches,
    load_line_graph_hpo_selection,
    load_line_graph_hpo_selection_row,
    resolve_line_graph_hpo_alignment_input_dim,
    resolve_line_graph_hpo_feature_attention_aligner_hparams,
    resolve_line_graph_hpo_feature_attention_max_batch_size,
    resolve_line_graph_hpo_feature_attention_role_dim,
    normalize_line_graph_run_hparams,
    resolve_line_graph_hpo_modular_selection,
    resolve_line_graph_hpo_runtime_contract,
    resolve_line_graph_hpo_support_example_limit,
    resolve_svd_rank_identity,
    validate_line_graph_hpo_selection_row_config,
    validate_line_graph_hpo_selection_metadata,
    validate_line_graph_hpo_study_contract,
)
import scripts.line_graph.utils as line_graph_utils
from scripts.line_graph.utils import build_source_checkout_provenance


_TEST_SOURCE_CHECKOUT = {
    "source_tree_digest": {
        "sha256": "test-source-tree",
    },
}


def _test_source_checkout() -> dict[str, object]:
    return copy.deepcopy(_TEST_SOURCE_CHECKOUT)


@pytest.fixture(autouse=True)
def _use_fast_hpo_current_source_checkout(monkeypatch):
    monkeypatch.setattr(
        "scripts.line_graph.line_graph_hpo_utils.build_source_checkout_provenance",
        _test_source_checkout,
    )


def _string_leaves(payload):
    if isinstance(payload, str):
        yield payload
    elif isinstance(payload, dict):
        for key, value in payload.items():
            yield from _string_leaves(key)
            yield from _string_leaves(value)
    elif isinstance(payload, (list, tuple)):
        for value in payload:
            yield from _string_leaves(value)


def _protocol_with_defaults(payload: dict[str, object]) -> dict[str, object]:
    modular_selection_payload = payload.get(
        "modular_selection",
        default_modular_pipeline_selection().to_dict(),
    )
    modular_selection = modular_pipeline_selection_from_mapping(
        modular_selection_payload if isinstance(modular_selection_payload, dict) else None
    )
    if modular_selection is None:
        modular_selection = default_modular_pipeline_selection()
    # Feature attention is the only alignment module, and the strict
    # validator requires its full protocol contract on every such row.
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
        **GROUPED_STRUCTURAL_HPO_PROTOCOL,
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
        "source_checkout": _test_source_checkout(),
        **feature_attention_defaults,
        **payload,
    }


def _selection_row_with_protocol(payload: dict[str, object]) -> dict[str, object]:
    protocol = _protocol_with_defaults(payload)
    modular_selection_payload = protocol.get("modular_selection")
    selection = modular_pipeline_selection_from_mapping(
        modular_selection_payload if isinstance(modular_selection_payload, dict) else None
    )
    # The synthetic rank source supplies the fixed-rank keys so the identity is
    # resolved for whichever semantics the selection implies. The feature-attention
    # path fixes no retained rank, so the resolved identity is
    # the rank-free one; the row still carries a config, as real aggregated rows do.
    synthetic_rank_source = {"top_k": 8, "svd_rank_k": 8}
    svd_rank_semantics, svd_rank_value = (
        resolve_svd_rank_identity(selection, synthetic_rank_source)
        if selection is not None
        else (SVD_RANK_SEMANTICS_NONE, None)
    )
    return {
        "backend": "dagformer",
        "is_complete": True,
        "selection_metric_contract_ok": True,
        "support_example_limit": protocol.get("support_example_limit"),
        "source_checkout": protocol["source_checkout"],
        "config": {"top_k": synthetic_rank_source["top_k"]},
        "modular_selection": (
            dict(modular_selection_payload)
            if isinstance(modular_selection_payload, dict)
            else modular_selection_payload
        ),
        COMPONENT_EDGE_PIPELINE_CONTRACT_FIELD: (
            current_component_edge_pipeline_contract(
                selection,
                endpoint_pooling=protocol.get("endpoint_pooling"),
                endpoint_combiner=protocol.get("endpoint_combiner"),
            )
            if selection is not None
            else None
        ),
        "svd_processing": protocol["svd_processing"],
        "graph_connectivity": protocol["graph_connectivity"],
        "is_graph_agnostic_control": protocol["is_graph_agnostic_control"],
        "svd_rank_semantics": svd_rank_semantics,
        "svd_rank_value": svd_rank_value,
        "protocol": protocol,
    }


def _persisted_top_k_selection() -> ModularPipelineSelection:
    """Build the persisted-artifact top-k alignment selection.

    ``top_k_truncation`` is not a selectable catalog option, but persisted
    artifacts and command-line surfaces still name it, so the resolvers must
    keep treating it as a non-feature-attention selection.
    """
    return ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_TOP_K,
        graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
    )


def _feature_attention_selection() -> ModularPipelineSelection:
    return ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity="observed_connectivity",
    )


def _write_checkpoint_artifact(
    path,
    *,
    case_ids: list[str],
    hpo_selection: dict[str, object],
    feature_bank_identity: dict[str, object],
):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "backend": "dagformer",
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
                "feature_bank_identity": dict(feature_bank_identity),
                "modular_selection": default_modular_pipeline_selection().to_dict(),
                "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
            },
            "state_dict": {},
        },
        path,
    )


def test_load_line_graph_hpo_selection_from_root_summary(tmp_path):
    summary_path = tmp_path / "summary.json"
    # The overriding config is carried through verbatim; the
    # feature-attention path records no retained-rank value to cross-check.
    summary_path.write_text(
        json.dumps(
            {
                "backends": {
                    "dagformer": {
                        **_selection_row_with_protocol({}),
                        "config": {"top_k": 8, "learning_rate": 3e-4},
                    }
                }
            }
        )
        + "\n"
    )

    selection = load_line_graph_hpo_selection(summary_path, backend="dagformer")

    assert selection == {"top_k": 8, "learning_rate": 3e-4}


def test_line_graph_hpo_summary_backends_uses_recorded_aggregate_backends(tmp_path):
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps({"backends": ["dagformer", "dirgnn"]}) + "\n"
    )

    assert line_graph_hpo_summary_backends(summary_path) == [
        GRAPH_LEARNING_DAGFORMER,
        GRAPH_LEARNING_DIRGNN,
    ]


def test_load_line_graph_hpo_selection_row_from_backend_summary_best_config(tmp_path):
    config_0 = get_line_graph_hpo_config("dagformer", 0)
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "selection_is_complete": True,
                "best_config": {
                    **_selection_row_with_protocol({}),
                    "config_idx": 0,
                    "config": config_0,
                },
                "results": [],
            }
        )
        + "\n"
    )

    selection = load_line_graph_hpo_selection_row(
        summary_path,
        backend="dagformer",
        require_complete=True,
    )

    assert selection["config"] == config_0
    assert selection["config_idx"] == 0
    assert selection["is_complete"] is True


def test_load_line_graph_hpo_selection_rejects_partial_when_required(tmp_path):
    selection_path = tmp_path / "best_config.json"
    selection_path.write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "is_complete": False,
                "config": {"top_k": 16},
            }
        )
        + "\n"
    )

    with pytest.raises(ValueError, match="not seed-complete"):
        load_line_graph_hpo_selection(
            selection_path,
            backend="dagformer",
            require_complete=True,
        )


def test_load_line_graph_hpo_selection_row_rejects_missing_best_config_mapping(tmp_path):
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "backends": {
                    "dagformer": None,
                }
            }
        )
        + "\n"
    )

    with pytest.raises(ValueError, match="does not contain one best-config mapping"):
        load_line_graph_hpo_selection_row(
            summary_path,
            backend="dagformer",
            require_complete=True,
        )


def test_load_line_graph_hpo_selection_row_rejects_non_finite_summary_values(tmp_path):
    selection_path = tmp_path / "best_config.json"
    selection_path.write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "is_complete": True,
                "selection_metric_contract_ok": True,
                "mean_best_metric": 0.72,
                "mean_best_step": float("nan"),
                "config": {"top_k": 16},
            }
        )
        + "\n"
    )

    with pytest.raises(ValueError, match="non-finite mean_best_step"):
        load_line_graph_hpo_selection_row(
            selection_path,
            backend="dagformer",
            require_complete=True,
        )


def test_load_line_graph_hpo_selection_row_rejects_stale_root_summary_winner(tmp_path):
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "backends": {
                    "dagformer": {
                        "backend": "dagformer",
                        "is_complete": True,
                        "selection_metric_contract_ok": True,
                        "config_idx": 0,
                        "config": {"top_k": 8},
                    }
                },
                "summaries": {
                    "dagformer": {
                        "best_config": {
                            "backend": "dagformer",
                            "is_complete": True,
                            "selection_metric_contract_ok": True,
                            "config_idx": 1,
                            "config": {"top_k": 16},
                        }
                    }
                },
            }
        )
        + "\n"
    )

    with pytest.raises(ValueError, match="stale or inconsistent best-config rows"):
        load_line_graph_hpo_selection_row(
            summary_path,
            backend="dagformer",
            require_complete=True,
        )


def test_load_line_graph_hpo_selection_row_rejects_stale_config_index_mapping(tmp_path):
    selection_path = tmp_path / "best_config.json"
    selection_path.write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "config_idx": 0,
                "is_complete": True,
                "selection_metric_contract_ok": True,
                "config": {"top_k": 999},
                "protocol": {
                    "search_profile": "full",
                    "modular_selection": default_modular_pipeline_selection().to_dict(),
                },
            }
        )
        + "\n"
    )

    with pytest.raises(ValueError, match="no longer matches config_idx=0"):
        load_line_graph_hpo_selection_row(
            selection_path,
            backend="dagformer",
            require_complete=True,
        )


def test_validate_line_graph_hpo_selection_row_config_rejects_stale_config_mapping():
    with pytest.raises(ValueError, match="no longer matches config_idx=0"):
        validate_line_graph_hpo_selection_row_config(
            {
                "backend": "dagformer",
                "config_idx": 0,
                "config": {"top_k": 999},
                "protocol": {
                    "search_profile": "full",
                    "modular_selection": default_modular_pipeline_selection().to_dict(),
                },
            },
            backend="dagformer",
            path="/tmp/selection_summary.json",
        )


def test_validate_line_graph_hpo_selection_row_config_rejects_retired_topk_alignment():
    """A selection row naming the top-k alignment cannot be replayed.

    ``top_k_truncation`` is outside the option registry, so an HPO selection
    naming it names a pipeline this code cannot build. Rejecting it here is
    what stops such a row from being promoted into a training run.
    """
    config = dict(get_line_graph_hpo_config("dagformer", 0))
    config["alignment_input_dim"] = 32

    with pytest.raises(ValueError, match="Unsupported feature-alignment module"):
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
                },
            },
            backend="dagformer",
            path="/tmp/selection_summary.json",
        )


def test_load_line_graph_hpo_selection_row_rejects_missing_selection_metric_contract_metadata(
    tmp_path,
):
    selection_path = tmp_path / "best_config.json"
    selection_path.write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "is_complete": True,
                "config": {"top_k": 16},
            }
        )
        + "\n"
    )

    with pytest.raises(ValueError, match="missing strict selection-metric contract metadata"):
        load_line_graph_hpo_selection_row(
            selection_path,
            backend="dagformer",
            require_complete=True,
        )


def test_apply_line_graph_hpo_overrides_only_overrides_known_keys():
    base = {key: f"base:{key}" for key in LINE_GRAPH_HPO_OVERRIDE_KEYS}
    base["irrelevant"] = "keep"

    resolved = apply_line_graph_hpo_overrides(
        base,
        {
            "learning_rate": 3e-4,
            "top_k": 16,
            "irrelevant": "drop",
        },
    )

    assert resolved["learning_rate"] == 3e-4
    assert resolved["top_k"] == 16
    assert resolved["irrelevant"] == "keep"


def test_extract_line_graph_run_hparams_reads_namespace_fields():
    source = SimpleNamespace(**{key: f"value:{key}" for key in LINE_GRAPH_HPO_OVERRIDE_KEYS})

    extracted = extract_line_graph_run_hparams(source)

    assert extracted == {key: f"value:{key}" for key in LINE_GRAPH_HPO_OVERRIDE_KEYS}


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
            graph_transformation=default_modular_pipeline_selection().graph_transformation,
            graph_learning=default_modular_pipeline_selection().graph_learning,
            graph_connectivity="observed_connectivity",
        ),
    )

    assert normalized["top_k"] is None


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
                    "graph_transformation": "structural_heterograph",
                    "graph_learning": "dagformer",
                    "graph_connectivity": "observed_connectivity",
                }
            },
        }
    )

    assert selection.to_dict() == {
        "feature_creation": "raw_features",
        "feature_alignment": "feature_attention",
        "graph_transformation": "structural_heterograph",
        "graph_learning": "dagformer",
        "graph_connectivity": "observed_connectivity",
    }
    assert line_graph_hpo_selection_modular_selection_dict(
        {"protocol": {"modular_selection": selection.to_dict()}}
    ) == selection.to_dict()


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
                        "graph_transformation": "structural_heterograph",
                        "graph_learning": "dagformer",
                        "graph_connectivity": "observed_connectivity",
                    }
                },
            }
        )


def test_validate_line_graph_hpo_study_contract_requires_protocol_modular_selection():
    feature_attention_selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
        graph_learning=GRAPH_LEARNING_DAGFORMER,
        graph_connectivity="observed_connectivity",
    )
    with pytest.raises(ValueError, match="protocol metadata is missing modular_selection"):
        validate_line_graph_hpo_study_contract(
            selection_row={
                **_selection_row_with_protocol({
                    "feature_bank_root": "/tmp/fb",
                    "feature_bank_identity": {
                        "feature_bank_root": "/tmp/fb",
                        "benchmark": "interpbench",
                        "case_ids": ["3"],
                        "case_manifest_hashes": {"3": "hash-3"},
                        "combined_sha256": "combined",
                    },
                    "case_ids": ["3"],
                    "full_case_bank_ids": ["3"],
                    "test_case_ids": ["67", "71"],
                    "structural_split_spec_path": "/tmp/split.json",
                    "structural_split_spec_payload": {"held_out_skeleton_ids": ["67"]},
                    "modular_selection": None,
                    "feature_attention_contract": None,
                }),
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
            structural_split_spec_path="/tmp/split.json",
            structural_split_spec_payload={"held_out_skeleton_ids": ["67"]},
        )


def test_validate_line_graph_hpo_selection_metadata_requires_source_checkout():
    row = _selection_row_with_protocol({})
    row.pop("source_checkout")

    with pytest.raises(ValueError, match="selection row metadata is missing source_checkout"):
        validate_line_graph_hpo_selection_metadata(
            row,
            surface="test surface",
        )


def test_validate_line_graph_hpo_selection_metadata_rejects_partial_source_checkout_drift():
    row = _selection_row_with_protocol({})
    row["source_checkout"] = {
        "git": {"commit": "different-commit"},
        "source_tree_digest": row["protocol"]["source_checkout"]["source_tree_digest"],
    }

    with pytest.raises(ValueError, match="source_checkout disagrees"):
        validate_line_graph_hpo_selection_metadata(
            row,
            surface="test surface",
            require_current_source_checkout=False,
        )


def test_validate_line_graph_hpo_selection_metadata_requires_graph_connectivity_for_controls():
    selection = ModularPipelineSelection(
        feature_creation=FEATURE_CREATION_RAW,
        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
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

    with pytest.raises(ValueError, match="selection row metadata is missing graph_connectivity"):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


def test_validate_line_graph_hpo_selection_metadata_rejects_row_graph_connectivity_alias():
    row = _selection_row_with_protocol({})
    row["graph_connectivity"] = "observed"

    with pytest.raises(ValueError, match="selection row graph_connectivity"):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


def test_validate_line_graph_hpo_selection_metadata_requires_row_selection_graph_connectivity():
    row = _selection_row_with_protocol({})
    del row["modular_selection"]["graph_connectivity"]

    with pytest.raises(ValueError, match="selection row modular_selection metadata is missing graph_connectivity"):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


def test_validate_line_graph_hpo_selection_metadata_requires_protocol_selection_graph_connectivity():
    row = _selection_row_with_protocol({})
    del row["protocol"]["modular_selection"]["graph_connectivity"]

    with pytest.raises(ValueError, match="protocol modular_selection metadata is missing graph_connectivity"):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


@pytest.mark.parametrize("graph_connectivity", ("", "observed"))
def test_validate_line_graph_hpo_selection_metadata_rejects_noncanonical_row_selection_graph_connectivity(
    graph_connectivity: str,
):
    row = _selection_row_with_protocol({})
    row["modular_selection"]["graph_connectivity"] = graph_connectivity

    with pytest.raises(ValueError, match="selection row modular_selection.graph_connectivity"):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


@pytest.mark.parametrize("graph_connectivity", ("", "observed"))
def test_validate_line_graph_hpo_selection_metadata_rejects_noncanonical_protocol_selection_graph_connectivity(
    graph_connectivity: str,
):
    row = _selection_row_with_protocol({})
    row["protocol"]["modular_selection"]["graph_connectivity"] = graph_connectivity

    with pytest.raises(ValueError, match="protocol modular_selection.graph_connectivity"):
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
    """Strict selection metadata refuses the retired top-k alignment outright.

    This is the surface post-HPO promotion reads, so a pre-removal selection
    must not survive it even when every other field is well formed.
    """
    row = _selection_row_with_protocol(
        {"modular_selection": _persisted_top_k_selection().to_dict()}
    )
    row["alignment_input_dim"] = 32
    row["config"] = {"alignment_input_dim": 32}
    row["protocol"]["alignment_input_dim"] = 32

    with pytest.raises(ValueError, match="Unsupported feature-alignment module"):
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
    # The default fixture row (the raw feature-attention selection)
    # must pass strict validation end to end, so the negative variants below
    # fail on exactly the mutation they introduce.
    validate_line_graph_hpo_selection_metadata(
        _selection_row_with_protocol({}),
        surface="test surface",
    )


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

    with pytest.raises(ValueError, match="grouped-CV protocol metadata"):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


def test_validate_line_graph_hpo_selection_metadata_rejects_missing_min_delta():
    row = _selection_row_with_protocol({})
    row["protocol"].pop("early_stopping_min_delta")

    with pytest.raises(ValueError, match="early_stopping_min_delta"):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


def test_validate_line_graph_hpo_selection_metadata_rejects_rank_value_on_rank_free_row():
    # The raw feature-attention path fixes no retained rank, so any
    # recorded value is a mis-attribution rather than a plausible rank.
    row = _selection_row_with_protocol({})
    assert row["svd_rank_semantics"] == "none"
    row["svd_rank_value"] = 8

    with pytest.raises(ValueError, match="svd_rank_value must be null"):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


def test_validate_line_graph_hpo_selection_metadata_rejects_mismatched_rank_semantics():
    row = _selection_row_with_protocol({})
    row["svd_rank_semantics"] = "top_k"

    with pytest.raises(
        ValueError, match="svd_rank_semantics disagrees with the row modular_selection"
    ):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


def test_validate_line_graph_hpo_selection_metadata_requires_explicit_svd_rank_value_key():
    # A null-valued path (raw feature attention, no SVD) must still carry the
    # svd_rank_value key explicitly.
    row = _selection_row_with_protocol(
        {"modular_selection": _feature_attention_selection().to_dict()}
    )
    assert row["svd_rank_value"] is None
    del row["svd_rank_value"]

    with pytest.raises(ValueError, match="missing svd_rank_value"):
        validate_line_graph_hpo_selection_metadata(row, surface="test surface")


def test_validate_line_graph_hpo_study_contract_rejects_source_tree_drift(monkeypatch):
    monkeypatch.setattr(
        "scripts.line_graph.line_graph_hpo_utils.build_source_checkout_provenance",
        lambda: {"source_tree_digest": {"sha256": "different-source"}},
    )

    with pytest.raises(ValueError, match="source tree does not match"):
        validate_line_graph_hpo_study_contract(
            selection_row=_selection_row_with_protocol({
                "feature_bank_root": "/tmp/fb",
                "feature_bank_identity": {
                    "feature_bank_root": "/tmp/fb",
                    "benchmark": "interpbench",
                    "case_ids": ["3"],
                    "case_manifest_hashes": {"3": "hash-3"},
                    "combined_sha256": "combined",
                },
                "case_ids": ["3"],
                "full_case_bank_ids": ["3"],
                "test_case_ids": ["67", "71"],
                "structural_split_spec_path": "/tmp/split.json",
                "structural_split_spec_payload": {"held_out_skeleton_ids": ["67"]},
            }),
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
            structural_split_spec_path="/tmp/split.json",
            structural_split_spec_payload={"held_out_skeleton_ids": ["67"]},
        )


def test_source_checkout_provenance_includes_vendored_submodule_sources(tmp_path):
    submodule_source = tmp_path / "submodules" / "tracrbench" / "dataset" / "case.py"
    submodule_source.parent.mkdir(parents=True)
    submodule_source.write_text("VALUE = 1\n", encoding="utf-8")

    first = build_source_checkout_provenance(tmp_path)["source_tree_digest"]
    submodule_source.write_text("VALUE = 2\n", encoding="utf-8")
    second = build_source_checkout_provenance(tmp_path)["source_tree_digest"]

    assert "submodules/tracrbench" in first["paths"]
    assert "submodules/acdc" in first["paths"]
    assert "submodules/iit" in first["paths"]
    assert "submodules/dagformer" in first["paths"]
    assert first["sha256"] != second["sha256"]


@pytest.mark.parametrize("submodule_name", ["acdc", "iit"])
def test_source_checkout_provenance_hashes_official_interpbench_dependencies(
    tmp_path,
    submodule_name,
):
    source = tmp_path / "submodules" / submodule_name / "module.py"
    source.parent.mkdir(parents=True)
    source.write_text("VALUE = 1\n", encoding="utf-8")

    first = build_source_checkout_provenance(tmp_path)["source_tree_digest"]
    source.write_text("VALUE = 2\n", encoding="utf-8")
    second = build_source_checkout_provenance(tmp_path)["source_tree_digest"]

    assert first["sha256"] != second["sha256"]


def test_source_checkout_provenance_hashes_runtime_requirements(tmp_path):
    requirements = (
        tmp_path / "requirements" / "official-interpbench-runtime-overlay.txt"
    )
    requirements.parent.mkdir(parents=True)
    requirements.write_text("package==1\n", encoding="utf-8")

    first = build_source_checkout_provenance(tmp_path)["source_tree_digest"]
    requirements.write_text("package==2\n", encoding="utf-8")
    second = build_source_checkout_provenance(tmp_path)["source_tree_digest"]

    assert "requirements" in first["paths"]
    assert ".txt" in first["suffixes"]
    assert first["sha256"] != second["sha256"]


def test_source_checkout_provenance_includes_vendored_runtime_assets(tmp_path):
    asset_path = (
        tmp_path
        / "submodules"
        / "tracrbench"
        / "dataset"
        / "make_task"
        / "input&output_encoder.pkl"
    )
    asset_path.parent.mkdir(parents=True)
    asset_path.write_bytes(b"encoder-v1")

    first = build_source_checkout_provenance(tmp_path)["source_tree_digest"]
    asset_path.write_bytes(b"encoder-v2")
    second = build_source_checkout_provenance(tmp_path)["source_tree_digest"]

    assert ".pkl" in first["suffixes"]
    assert ".pt" in first["suffixes"]
    assert first["sha256"] != second["sha256"]


def test_source_checkout_provenance_is_not_stale_after_same_process_change(tmp_path):
    source_path = tmp_path / "src" / "mi" / "module.py"
    source_path.parent.mkdir(parents=True)
    source_path.write_text("VALUE = 1\n", encoding="utf-8")

    first = build_source_checkout_provenance(tmp_path)["source_tree_digest"]
    source_path.write_text("VALUE = 2\n", encoding="utf-8")
    second = build_source_checkout_provenance(tmp_path)["source_tree_digest"]

    assert first["sha256"] != second["sha256"]


def test_source_checkout_provenance_does_not_record_checkout_path(tmp_path):
    source_path = tmp_path / "src" / "mi" / "module.py"
    source_path.parent.mkdir(parents=True)
    source_path.write_text("VALUE = 1\n", encoding="utf-8")

    provenance = build_source_checkout_provenance(tmp_path)

    assert "checkout_path" not in provenance
    serialized = json.dumps(provenance, sort_keys=True)
    json_escaped_path = json.dumps(str(tmp_path))[1:-1]
    forbidden_fragments = {str(tmp_path), tmp_path.as_posix(), json_escaped_path}
    assert not any(fragment in serialized for fragment in forbidden_fragments)
    assert not any(
        fragment in leaf
        for leaf in _string_leaves(provenance)
        for fragment in forbidden_fragments
    )


def test_source_checkout_provenance_submodule_fallback_is_path_free(
    tmp_path,
    monkeypatch,
):
    source_path = tmp_path / "src" / "mi" / "module.py"
    source_path.parent.mkdir(parents=True)
    source_path.write_text("VALUE = 1\n", encoding="utf-8")

    def fake_git_text(root, *args):
        if args == ("status", "--porcelain", "--ignore-submodules=none", "--", *line_graph_utils._SOURCE_TREE_ROOTS):
            return ""
        if args == ("rev-parse", "HEAD"):
            return "abc123"
        if args == ("rev-parse", "--abbrev-ref", "HEAD"):
            return "main"
        if args == ("submodule", "status", "--recursive"):
            raise subprocess.CalledProcessError(
                returncode=1,
                cmd=["git", "-c", f"safe.directory={root}", *args],
            )
        raise AssertionError(args)

    monkeypatch.setattr(line_graph_utils, "_git_text", fake_git_text)

    provenance = build_source_checkout_provenance(tmp_path)

    assert provenance["git"]["submodule_status_available"] is False
    assert provenance["git"]["submodule_status_error_type"] == "CalledProcessError"
    serialized = json.dumps(provenance, sort_keys=True)
    json_escaped_path = json.dumps(str(tmp_path))[1:-1]
    forbidden_fragments = {str(tmp_path), tmp_path.as_posix(), json_escaped_path}
    assert not any(fragment in serialized for fragment in forbidden_fragments)
    assert not any(
        fragment in leaf
        for leaf in _string_leaves(provenance)
        for fragment in forbidden_fragments
    )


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
    with pytest.raises(ValueError, match="feature_attention_max_batch_size does not match"):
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


def test_resolve_line_graph_hpo_feature_attention_batch_size_allows_empty_topk_noop():
    assert (
        resolve_line_graph_hpo_feature_attention_max_batch_size(
            selection_row={
                "backend": "dagformer",
                "protocol": {
                    "modular_selection": _persisted_top_k_selection().to_dict(),
                    "feature_attention_max_batch_size": None,
                },
            },
            cli_feature_attention_max_batch_size=0,
            surface="test surface",
        )
        is None
    )


def test_resolve_line_graph_hpo_feature_attention_batch_size_rejects_topk_cli_knob():
    with pytest.raises(ValueError, match="only valid for feature-attention"):
        resolve_line_graph_hpo_feature_attention_max_batch_size(
            selection_row={
                "backend": "dagformer",
                "protocol": {
                    "modular_selection": _persisted_top_k_selection().to_dict(),
                    "feature_attention_max_batch_size": None,
                },
            },
            cli_feature_attention_max_batch_size=8,
            surface="test surface",
        )


def test_resolve_line_graph_hpo_feature_attention_batch_size_rejects_polluted_topk_row():
    with pytest.raises(ValueError, match="only valid for feature-attention"):
        resolve_line_graph_hpo_feature_attention_max_batch_size(
            selection_row={
                "backend": "dagformer",
                "feature_attention_max_batch_size": 1,
                "protocol": {
                    "modular_selection": _persisted_top_k_selection().to_dict(),
                    "feature_attention_max_batch_size": None,
                },
            },
            cli_feature_attention_max_batch_size=0,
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
                "modular_selection": ModularPipelineSelection(
                    feature_creation=FEATURE_CREATION_RAW,
                    feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                    graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
                    graph_learning=GRAPH_LEARNING_DAGFORMER,
                    graph_connectivity="observed_connectivity",
                ).to_dict(),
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
                    "modular_selection": ModularPipelineSelection(
                        feature_creation=FEATURE_CREATION_RAW,
                        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                        graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
                        graph_learning=GRAPH_LEARNING_DAGFORMER,
                        graph_connectivity="observed_connectivity",
                    ).to_dict(),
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
                    "modular_selection": ModularPipelineSelection(
                        feature_creation=FEATURE_CREATION_RAW,
                        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                        graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
                        graph_learning=GRAPH_LEARNING_DAGFORMER,
                        graph_connectivity="observed_connectivity",
                    ).to_dict(),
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
                    "modular_selection": ModularPipelineSelection(
                        feature_creation=FEATURE_CREATION_RAW,
                        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                        graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
                        graph_learning=GRAPH_LEARNING_DAGFORMER,
                        graph_connectivity="observed_connectivity",
                    ).to_dict(),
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
    with pytest.raises(ValueError, match="missing explicit feature_attention_num_layers"):
        resolve_line_graph_hpo_feature_attention_aligner_hparams(
            selection_row={
                "backend": "dagformer",
                "protocol": {
                    "modular_selection": ModularPipelineSelection(
                        feature_creation=FEATURE_CREATION_RAW,
                        feature_alignment=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                        graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
                        graph_learning=GRAPH_LEARNING_DAGFORMER,
                        graph_connectivity="observed_connectivity",
                    ).to_dict(),
                },
            },
            cli_feature_attention_num_layers=None,
            cli_feature_attention_num_heads=None,
            surface="test surface",
        )


def test_resolve_line_graph_hpo_runtime_contract_uses_hpo_feature_attention_alignment_dim():
    modular_selection, alignment_input_dim = resolve_line_graph_hpo_runtime_contract(
        selection_row={
            "backend": "dagformer",
            "config": {"cases_per_step": 4},
            "alignment_input_dim": 32,
            "protocol": {
                "modular_selection": {
                    "feature_creation": "raw_features",
                    "svd_processing": "no_svd",
                    "feature_alignment": "feature_attention",
                    "graph_transformation": "line_digraph",
                    "graph_learning": "dagformer",
                    "graph_connectivity": GRAPH_CONNECTIVITY_OBSERVED,
                }
            },
        },
        cli_modular_selection=default_modular_pipeline_selection(),
        cli_alignment_input_dim=0,
        surface="test surface",
    )

    assert modular_selection.feature_alignment == FEATURE_ALIGNMENT_FEATURE_ATTENTION
    assert alignment_input_dim == 32


def test_resolve_line_graph_hpo_runtime_contract_allows_cli_alignment_dim_for_default_cli_selection():
    modular_selection, alignment_input_dim = resolve_line_graph_hpo_runtime_contract(
        selection_row={
            "backend": "dagformer",
            "config": {"cases_per_step": 4},
            "alignment_input_dim": 32,
            "protocol": {
                "modular_selection": {
                    "feature_creation": "raw_features",
                    "svd_processing": "no_svd",
                    "feature_alignment": "feature_attention",
                    "graph_transformation": "line_digraph",
                    "graph_learning": "dagformer",
                    "graph_connectivity": GRAPH_CONNECTIVITY_OBSERVED,
                }
            },
        },
        cli_modular_selection=default_modular_pipeline_selection(),
        cli_alignment_input_dim=32,
        surface="test surface",
    )

    assert modular_selection.feature_alignment == FEATURE_ALIGNMENT_FEATURE_ATTENTION
    assert alignment_input_dim == 32


def test_resolve_line_graph_hpo_runtime_contract_rejects_missing_feature_attention_alignment_dim():
    with pytest.raises(ValueError, match="missing alignment_input_dim"):
        resolve_line_graph_hpo_runtime_contract(
            selection_row={
                "backend": "dagformer",
                "config": {"cases_per_step": 4},
                "protocol": {
                    "modular_selection": {
                        "feature_creation": "raw_features",
                        "svd_processing": "no_svd",
                        "feature_alignment": "feature_attention",
                        "graph_transformation": "line_digraph",
                        "graph_learning": "dagformer",
                        "graph_connectivity": GRAPH_CONNECTIVITY_OBSERVED,
                    }
                },
            },
            cli_modular_selection=default_modular_pipeline_selection(),
            cli_alignment_input_dim=0,
            surface="test surface",
        )


def test_resolve_line_graph_hpo_runtime_contract_rejects_invalid_cli_tuple():
    with pytest.raises(ValueError, match="not executable"):
        resolve_line_graph_hpo_runtime_contract(
            selection_row=None,
            cli_modular_selection=ModularPipelineSelection(
                feature_creation=FEATURE_CREATION_RAW,
                feature_alignment=FEATURE_ALIGNMENT_TOP_K,
                graph_transformation=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
                graph_learning=GRAPH_LEARNING_DAGFORMER,
                graph_connectivity="observed_connectivity",
            ),
            cli_alignment_input_dim=0,
            surface="test surface",
        )


def test_resolve_line_graph_hpo_runtime_contract_rejects_removed_tabpfn_hpo_tuple():
    with pytest.raises(ValueError, match="not executable"):
        resolve_line_graph_hpo_runtime_contract(
            selection_row={
                "backend": "dagformer",
                "alignment_input_dim": 32,
                "config": {"alignment_input_dim": 32},
                "protocol": {
                    "alignment_input_dim": 32,
                    "modular_selection": {
                        "feature_creation": "raw_features",
                        "svd_processing": "no_svd",
                        "feature_alignment": "tabpfn_feature_attention",
                        "graph_transformation": GRAPH_TRANSFORMATION_HETEROGRAPH,
                        "graph_learning": GRAPH_LEARNING_DAGFORMER,
                        "graph_connectivity": GRAPH_CONNECTIVITY_OBSERVED,
                    },
                },
            },
            cli_modular_selection=default_modular_pipeline_selection(),
            cli_alignment_input_dim=0,
            surface="test surface",
        )


def test_validate_line_graph_hpo_study_contract_rejects_case_bank_drift():
    with pytest.raises(ValueError, match="case bank does not match"):
        validate_line_graph_hpo_study_contract(
            selection_row={
                **_selection_row_with_protocol({
                    "feature_bank_root": "/tmp/fb",
                    "feature_bank_identity": {
                        "feature_bank_root": "/tmp/fb",
                        "benchmark": "interpbench",
                        "case_ids": ["3", "4"],
                        "case_manifest_hashes": {"3": "hash-3", "4": "hash-4"},
                        "combined_sha256": "combined",
                    },
                    "case_ids": ["3", "4"],
                    "full_case_bank_ids": ["3", "4"],
                    "test_case_ids": ["67", "71"],
                    "structural_split_spec_path": "/tmp/split.json",
                    "structural_split_spec_payload": {"held_out_skeleton_ids": ["67"]},
                }),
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
            structural_split_spec_path="/tmp/split.json",
            structural_split_spec_payload={"held_out_skeleton_ids": ["67"]},
        )


def test_validate_line_graph_hpo_study_contract_rejects_feature_bank_identity_drift(
    monkeypatch,
):
    monkeypatch.setattr(
        "scripts.line_graph.line_graph_hpo_utils.build_feature_bank_content_identity",
        lambda *_args, **_kwargs: {
            "feature_bank_root": "/tmp/fb",
            "benchmark": "interpbench",
            "case_ids": ["3"],
            "case_manifest_hashes": {"3": "new-hash"},
            "combined_sha256": "new-combined",
        },
    )

    with pytest.raises(ValueError, match="feature-bank content identity does not match"):
        validate_line_graph_hpo_study_contract(
            selection_row={
                **_selection_row_with_protocol({
                    "feature_bank_root": "/tmp/fb",
                    "feature_bank_identity": {
                        "feature_bank_root": "/tmp/fb",
                        "benchmark": "interpbench",
                        "case_ids": ["3"],
                        "case_manifest_hashes": {"3": "old-hash"},
                        "combined_sha256": "old-combined",
                    },
                    "case_ids": ["3"],
                    "full_case_bank_ids": ["3"],
                    "test_case_ids": ["67", "71"],
                    "structural_split_spec_path": "/tmp/split.json",
                    "structural_split_spec_payload": {"held_out_skeleton_ids": ["67"]},
                }),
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
            structural_split_spec_path="/tmp/split.json",
            structural_split_spec_payload={"held_out_skeleton_ids": ["67"]},
        )


def _runtime_feature_identity(*, data_root: str, combined_sha256: str):
    return {
        "identity_schema_version": 2,
        "feature_source": "runtime_interpbench",
        "data_root": data_root,
        "benchmark": "interpbench",
        "runtime_pool_sizes": {
            "train_support_size": 4,
            "train_query_size": 1,
        },
        "runtime_support_contract": {
            "train_support_scope": "support_example_limit",
            "validation_support_scope": "sampled_eval",
            "validation_example_count": 100,
        },
        "runtime_code_hashes": {"loader.py": "code-hash"},
        "case_ids": ["3"],
        "case_content_hashes": {"3": "content-hash"},
        "case_file_hashes": {"3": {"model": "model-hash"}},
        "combined_sha256": combined_sha256,
    }


def test_runtime_parent_data_contract_allows_job_local_root_and_code_identity():
    observed = _runtime_feature_identity(
        data_root="/tmp/hpo-job/data",
        combined_sha256="hpo-combined",
    )
    expected = _runtime_feature_identity(
        data_root="/data/maintained",
        combined_sha256="promotion-combined",
    )
    expected["runtime_code_hashes"] = {"loader.py": "promotion-code-hash"}

    assert _runtime_feature_identity_matches_parent_data_contract(observed, expected)


@pytest.mark.parametrize(
    ("field", "drifted_value"),
    [
        ("identity_schema_version", 3),
        ("feature_source", "feature_bank"),
        ("benchmark", "other"),
        ("runtime_pool_sizes", {"train_support_size": 8, "train_query_size": 1}),
        ("runtime_support_contract", {"train_support_scope": "different"}),
        ("case_ids", ["4"]),
        ("case_content_hashes", {"3": "different"}),
        ("case_file_hashes", {"3": {"model": "different"}}),
    ],
)
def test_runtime_parent_data_contract_rejects_scientific_drift(
    field,
    drifted_value,
):
    observed = _runtime_feature_identity(
        data_root="/tmp/hpo-job/data",
        combined_sha256="hpo-combined",
    )
    expected = _runtime_feature_identity(
        data_root="/data/maintained",
        combined_sha256="promotion-combined",
    )
    expected[field] = drifted_value

    assert not _runtime_feature_identity_matches_parent_data_contract(
        observed,
        expected,
    )


def test_validate_line_graph_hpo_study_contract_allows_split_card_path_relocation():
    feature_bank_identity = {
        "feature_bank_root": "/tmp/fb",
        "benchmark": "interpbench",
        "case_ids": ["3"],
        "case_manifest_hashes": {"3": "hash-3"},
        "combined_sha256": "combined",
    }

    validate_line_graph_hpo_study_contract(
        selection_row={
            **_selection_row_with_protocol({
                "feature_bank_root": "/tmp/fb",
                "feature_bank_identity": feature_bank_identity,
                "case_ids": ["3"],
                "full_case_bank_ids": ["3"],
                "test_case_ids": ["67", "71"],
                "structural_split_spec_path": "/old/checkout/config/interpbench_structural_split.json",
                "structural_split_spec_payload": {"held_out_skeleton_ids": ["67"]},
            }),
            "backend": "dagformer",
            "full_case_bank_ids": ["3"],
            "test_case_ids": ["67", "71"],
        },
        feature_bank_root="/tmp/fb",
        feature_source_identity=feature_bank_identity,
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
        structural_split_spec_path="/new/checkout/config/interpbench_structural_split.json",
        structural_split_spec_payload={"held_out_skeleton_ids": ["67"]},
    )


def test_validate_line_graph_hpo_study_contract_allows_split_card_diagnostic_count_drift():
    feature_bank_identity = {
        "feature_bank_root": "/tmp/fb",
        "benchmark": "interpbench",
        "case_ids": ["3"],
        "case_manifest_hashes": {"3": "hash-3"},
        "combined_sha256": "combined",
    }

    validate_line_graph_hpo_study_contract(
        selection_row={
            **_selection_row_with_protocol({
                "feature_bank_root": "/tmp/fb",
                "feature_bank_identity": feature_bank_identity,
                "case_ids": ["3"],
                "full_case_bank_ids": ["3"],
                "test_case_ids": ["67", "71"],
                "structural_split_spec_path": "/old/checkout/config/interpbench_structural_split.json",
                "structural_split_spec_payload": {"held_out_skeleton_ids": ["67"]},
            }),
            "backend": "dagformer",
            "full_case_bank_ids": ["3"],
            "test_case_ids": ["67", "71"],
        },
        feature_bank_root="/tmp/fb",
        feature_source_identity=feature_bank_identity,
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
        structural_split_spec_path="/new/checkout/config/interpbench_structural_split.json",
        structural_split_spec_payload={
            "held_out_skeleton_ids": ["67"],
            "protocol_counts": {"train_cv_case_count": 12},
        },
    )


def test_validate_line_graph_hpo_study_contract_rejects_split_card_contract_drift():
    feature_bank_identity = {
        "feature_bank_root": "/tmp/fb",
        "benchmark": "interpbench",
        "case_ids": ["3"],
        "case_manifest_hashes": {"3": "hash-3"},
        "combined_sha256": "combined",
    }

    with pytest.raises(ValueError, match="split card contract payload does not match"):
        validate_line_graph_hpo_study_contract(
            selection_row={
                **_selection_row_with_protocol({
                    "feature_bank_root": "/tmp/fb",
                    "feature_bank_identity": feature_bank_identity,
                    "case_ids": ["3"],
                    "full_case_bank_ids": ["3"],
                    "test_case_ids": ["67", "71"],
                    "structural_split_spec_path": "/old/checkout/config/interpbench_structural_split.json",
                    "structural_split_spec_payload": {"held_out_skeleton_ids": ["67"]},
                }),
                "backend": "dagformer",
                "full_case_bank_ids": ["3"],
                "test_case_ids": ["67", "71"],
            },
            feature_bank_root="/tmp/fb",
            feature_source_identity=feature_bank_identity,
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
            structural_split_spec_path="/new/checkout/config/interpbench_structural_split.json",
            structural_split_spec_payload={
                "held_out_skeleton_ids": ["68"],
                "protocol_counts": {"train_cv_case_count": 12},
            },
        )


def test_validate_line_graph_hpo_study_contract_rejects_case_inventory_disagreement_between_row_and_protocol():
    with pytest.raises(ValueError, match="recorded train/CV inventory disagrees"):
        validate_line_graph_hpo_study_contract(
            selection_row={
                **_selection_row_with_protocol({
                    "feature_bank_root": "/tmp/fb",
                    "feature_bank_identity": {
                        "feature_bank_root": "/tmp/fb",
                        "benchmark": "interpbench",
                        "case_ids": ["3", "4"],
                        "case_manifest_hashes": {"3": "hash-3", "4": "hash-4"},
                        "combined_sha256": "combined",
                    },
                    "case_ids": ["3", "4"],
                    "full_case_bank_ids": ["3", "4"],
                    "test_case_ids": ["67", "71"],
                    "structural_split_spec_path": "/tmp/split.json",
                    "structural_split_spec_payload": {"held_out_skeleton_ids": ["67"]},
                }),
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
            structural_split_spec_path="/tmp/split.json",
            structural_split_spec_payload={"held_out_skeleton_ids": ["67"]},
        )


def test_validate_line_graph_hpo_study_contract_rejects_full_bank_inventory_drift():
    with pytest.raises(ValueError, match="full-bank inventory does not match"):
        validate_line_graph_hpo_study_contract(
            selection_row={
                **_selection_row_with_protocol({
                    "feature_bank_root": "/tmp/fb",
                    "feature_bank_identity": {
                        "feature_bank_root": "/tmp/fb",
                        "benchmark": "interpbench",
                        "case_ids": ["3"],
                        "case_manifest_hashes": {"3": "hash-3"},
                        "combined_sha256": "combined",
                    },
                    "case_ids": ["3"],
                    "full_case_bank_ids": ["3", "4"],
                    "test_case_ids": ["67", "71"],
                    "structural_split_spec_path": "/tmp/split.json",
                    "structural_split_spec_payload": {"held_out_skeleton_ids": ["67"]},
                }),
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
            structural_split_spec_path="/tmp/split.json",
            structural_split_spec_payload={"held_out_skeleton_ids": ["67"]},
        )


def test_validate_line_graph_hpo_study_contract_rejects_held_out_inventory_drift(
    monkeypatch,
):
    monkeypatch.setattr(
        "scripts.line_graph.line_graph_hpo_utils.build_feature_bank_content_identity",
        lambda *_args, **_kwargs: {
            "feature_bank_root": "/tmp/fb",
            "benchmark": "interpbench",
            "case_ids": ["3"],
            "case_manifest_hashes": {"3": "hash-3"},
            "combined_sha256": "combined",
        },
    )
    with pytest.raises(ValueError, match="held-out inventory does not match"):
        validate_line_graph_hpo_study_contract(
            selection_row={
                **_selection_row_with_protocol({
                    "feature_bank_root": "/tmp/fb",
                    "feature_bank_identity": {
                        "feature_bank_root": "/tmp/fb",
                        "benchmark": "interpbench",
                        "case_ids": ["3"],
                        "case_manifest_hashes": {"3": "hash-3"},
                        "combined_sha256": "combined",
                    },
                    "case_ids": ["3"],
                    "full_case_bank_ids": ["3"],
                    "test_case_ids": ["67"],
                    "structural_split_spec_path": "/tmp/split.json",
                    "structural_split_spec_payload": {"held_out_skeleton_ids": ["67"]},
                }),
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
            structural_split_spec_path="/tmp/split.json",
            structural_split_spec_payload={"held_out_skeleton_ids": ["67"]},
        )


def test_validate_line_graph_hpo_study_contract_rejects_missing_support_limit():
    with pytest.raises(ValueError, match="missing support_example_limit"):
        validate_line_graph_hpo_study_contract(
            selection_row={
                **_selection_row_with_protocol({
                    "feature_bank_root": "/tmp/fb",
                    "feature_bank_identity": {
                        "feature_bank_root": "/tmp/fb",
                        "benchmark": "interpbench",
                        "case_ids": ["3"],
                        "case_manifest_hashes": {"3": "hash-3"},
                        "combined_sha256": "combined",
                    },
                    "case_ids": ["3"],
                    "full_case_bank_ids": ["3"],
                    "test_case_ids": ["67", "71"],
                    "support_example_limit": None,
                    "structural_split_spec_path": "/tmp/split.json",
                    "structural_split_spec_payload": {"held_out_skeleton_ids": ["67"]},
                }),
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
            structural_split_spec_path="/tmp/split.json",
            structural_split_spec_payload={"held_out_skeleton_ids": ["67"]},
        )


def test_validate_line_graph_hpo_study_contract_rejects_protocol_metadata_drift():
    with pytest.raises(ValueError, match="grouped-CV protocol metadata"):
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
                    "feature_bank_identity": {
                        "feature_bank_root": "/tmp/fb",
                        "benchmark": "interpbench",
                        "case_ids": ["3"],
                        "case_manifest_hashes": {"3": "hash-3"},
                        "combined_sha256": "combined",
                    },
                    "case_ids": ["3"],
                    "full_case_bank_ids": ["3"],
                    "test_case_ids": ["67", "71"],
                    "structural_split_spec_path": "/tmp/split.json",
                    "structural_split_spec_payload": {"held_out_skeleton_ids": ["67"]},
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
            structural_split_spec_path="/tmp/split.json",
            structural_split_spec_payload={"held_out_skeleton_ids": ["67"]},
        )


def test_line_graph_train_metrics_artifact_matches_checks_feature_bank_identity(tmp_path):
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
                "feature_alignment_spec": {
                    "alignment_kind": "top_k_truncation",
                    "top_k": 8,
                    "input_dim": 32,
                },
                "trainer_config": {
                    "hpo_selection": {"backend": "dagformer"},
                    "feature_bank_identity": {
                        "feature_bank_root": "/tmp/fb",
                        "benchmark": "interpbench",
                        "case_ids": ["3"],
                        "case_manifest_hashes": {"3": "hash-3"},
                        "combined_sha256": "combined",
                    },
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
        feature_bank_identity={
            "feature_bank_root": "/tmp/fb",
            "benchmark": "interpbench",
            "case_ids": ["3"],
            "case_manifest_hashes": {"3": "hash-3"},
            "combined_sha256": "combined",
        },
    )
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
        feature_bank_identity={
            "feature_bank_root": "/tmp/fb",
            "benchmark": "interpbench",
            "case_ids": ["3"],
            "case_manifest_hashes": {"3": "hash-3"},
            "combined_sha256": "stale",
        },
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
        feature_bank_identity={
            "feature_bank_root": "/tmp/fb",
            "benchmark": "interpbench",
            "case_ids": ["3"],
            "case_manifest_hashes": {"3": "hash-3"},
            "combined_sha256": "combined",
        },
    )


def test_line_graph_train_metrics_artifact_matches_rejects_stale_trainer_modular_selection(tmp_path):
    metrics_path = tmp_path / "metrics.json"
    feature_bank_identity = {
        "feature_bank_root": "/tmp/fb",
        "benchmark": "interpbench",
        "case_ids": ["3"],
        "case_manifest_hashes": {"3": "hash-3"},
        "combined_sha256": "combined",
    }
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
        "feature_alignment_spec": {
            "alignment_kind": "top_k_truncation",
            "top_k": 8,
            "input_dim": 32,
        },
        "trainer_config": {
            "hpo_selection": {"backend": "dagformer"},
            "feature_bank_identity": feature_bank_identity,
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
        feature_bank_identity=feature_bank_identity,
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
        feature_bank_identity=feature_bank_identity,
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
        feature_bank_identity=feature_bank_identity,
    )


def test_line_graph_checkpoint_artifact_matches_checks_feature_bank_identity(tmp_path):
    checkpoint_path = tmp_path / "line_graph_dagformer.pt"
    feature_bank_identity = {
        "feature_bank_root": "/tmp/fb",
        "benchmark": "interpbench",
        "case_ids": ["3"],
        "case_manifest_hashes": {"3": "hash-3"},
        "combined_sha256": "combined",
    }
    _write_checkpoint_artifact(
        checkpoint_path,
        case_ids=["3"],
        hpo_selection={"backend": "dagformer"},
        feature_bank_identity=feature_bank_identity,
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
        feature_bank_identity=feature_bank_identity,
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
        hpo_selection={"backend": "dagformer"},
        feature_bank_identity={**feature_bank_identity, "combined_sha256": "stale"},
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
        feature_bank_identity=feature_bank_identity,
    )


def test_line_graph_checkpoint_artifact_matches_dirgnn_operator_contract(tmp_path):
    checkpoint_path = tmp_path / "line_graph_dirgnn.pt"
    selection_payload = default_modular_pipeline_selection().to_dict()
    selection_payload["graph_learning"] = GRAPH_LEARNING_DIRGNN
    selection = modular_pipeline_selection_from_mapping(selection_payload)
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


def test_line_graph_checkpoint_artifact_matches_rejects_stale_locked_checkpoint(
    tmp_path,
):
    checkpoint_path = tmp_path / "line_graph_dagformer.pt"
    feature_bank_identity = {
        "feature_bank_root": "/tmp/fb",
        "benchmark": "interpbench",
        "case_ids": ["3"],
        "case_manifest_hashes": {"3": "hash-3"},
        "combined_sha256": "combined",
    }
    _write_checkpoint_artifact(
        checkpoint_path,
        case_ids=["3"],
        hpo_selection={"backend": "dagformer"},
        feature_bank_identity=feature_bank_identity,
    )
    write_artifact_lock(
        tmp_path / "artifact_lock.json",
        build_artifact_lock_payload(tmp_path, artifact_set="line-graph-hpo"),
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
        feature_bank_identity=feature_bank_identity,
    )

    checkpoint_payload = torch.load(checkpoint_path, map_location="cpu")
    checkpoint_payload["unused_metadata"] = "changed"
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
        feature_bank_identity=feature_bank_identity,
    )


def test_line_graph_checkpoint_artifact_matches_rejects_stale_trainer_modular_selection(tmp_path):
    checkpoint_path = tmp_path / "line_graph_dagformer.pt"
    feature_bank_identity = {
        "feature_bank_root": "/tmp/fb",
        "benchmark": "interpbench",
        "case_ids": ["3"],
        "case_manifest_hashes": {"3": "hash-3"},
        "combined_sha256": "combined",
    }
    _write_checkpoint_artifact(
        checkpoint_path,
        case_ids=["3"],
        hpo_selection={"backend": "dagformer"},
        feature_bank_identity=feature_bank_identity,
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
        feature_bank_identity=feature_bank_identity,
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
        feature_bank_identity=feature_bank_identity,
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
        feature_bank_identity=feature_bank_identity,
    )


def test_assert_line_graph_run_artifacts_reusable_rejects_mismatched_existing_metrics(tmp_path):
    checkpoint_path = tmp_path / "line_graph_dagformer.pt"
    metrics_path = tmp_path / "line_graph_dagformer_metrics.json"
    _write_checkpoint_artifact(
        checkpoint_path,
        case_ids=["wrong"],
        hpo_selection={"backend": "dagformer"},
        feature_bank_identity={
            "feature_bank_root": "/tmp/fb",
            "benchmark": "interpbench",
            "case_ids": ["wrong"],
            "case_manifest_hashes": {"wrong": "hash"},
            "combined_sha256": "wrong",
        },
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
                    "feature_bank_identity": {
                        "feature_bank_root": "/tmp/fb",
                        "benchmark": "interpbench",
                        "case_ids": ["wrong"],
                        "case_manifest_hashes": {"wrong": "hash"},
                        "combined_sha256": "wrong",
                    },
                },
            }
        )
        + "\n"
    )

    with pytest.raises(ValueError, match="refuses to overwrite mismatched existing run artifacts"):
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
            feature_bank_identity={
                "feature_bank_root": "/tmp/fb",
                "benchmark": "interpbench",
                "case_ids": ["3"],
                "case_manifest_hashes": {"3": "hash-3"},
                "combined_sha256": "combined",
            },
            surface="test surface",
        )


def test_assert_line_graph_run_artifacts_reusable_rejects_stale_locked_metrics(
    tmp_path,
):
    checkpoint_path = tmp_path / "line_graph_dagformer.pt"
    metrics_path = tmp_path / "line_graph_dagformer_metrics.json"
    feature_bank_identity = {
        "feature_bank_root": "/tmp/fb",
        "benchmark": "interpbench",
        "case_ids": ["3"],
        "case_manifest_hashes": {"3": "hash-3"},
        "combined_sha256": "combined",
    }
    feature_alignment_spec = {
        "alignment_kind": "top_k_truncation",
        "top_k": 8,
        "input_dim": 32,
    }
    trainer_config = {
        "hpo_selection": {"backend": "dagformer"},
        "feature_bank_identity": feature_bank_identity,
        "modular_selection": default_modular_pipeline_selection().to_dict(),
        "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
    }
    _write_checkpoint_artifact(
        checkpoint_path,
        case_ids=["3"],
        hpo_selection={"backend": "dagformer"},
        feature_bank_identity=feature_bank_identity,
    )
    metrics_payload = {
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
        "feature_alignment_spec": feature_alignment_spec,
        "trainer_config": trainer_config,
    }
    metrics_path.write_text(json.dumps(metrics_payload), encoding="utf-8")
    write_artifact_lock(
        tmp_path / "artifact_lock.json",
        build_artifact_lock_payload(tmp_path, artifact_set="line-graph-hpo"),
    )

    assert_line_graph_run_artifacts_reusable(
        checkpoint_path=checkpoint_path,
        metrics_path=metrics_path,
        backend="dagformer",
        case_ids=["3"],
        modular_selection=default_modular_pipeline_selection().to_dict(),
        feature_alignment_spec=feature_alignment_spec,
        hpo_selection={"backend": "dagformer"},
        feature_bank_identity=feature_bank_identity,
        surface="test surface",
    )

    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match="mismatched existing run artifacts"):
        assert_line_graph_run_artifacts_reusable(
            checkpoint_path=checkpoint_path,
            metrics_path=metrics_path,
            backend="dagformer",
            case_ids=["3"],
            modular_selection=default_modular_pipeline_selection().to_dict(),
            feature_alignment_spec=feature_alignment_spec,
            hpo_selection={"backend": "dagformer"},
            feature_bank_identity=feature_bank_identity,
            surface="test surface",
        )


def test_assert_line_graph_run_artifacts_reusable_rejects_partial_run_pair(tmp_path):
    checkpoint_path = tmp_path / "line_graph_dagformer.pt"
    metrics_path = tmp_path / "line_graph_dagformer_metrics.json"
    checkpoint_path.write_text("checkpoint", encoding="utf-8")

    with pytest.raises(ValueError, match="partially populated run artifacts"):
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
            feature_bank_identity={
                "feature_bank_root": "/tmp/fb",
                "benchmark": "interpbench",
                "case_ids": ["3"],
                "case_manifest_hashes": {"3": "hash-3"},
                "combined_sha256": "combined",
            },
            surface="test surface",
        )


def test_assert_line_graph_run_artifacts_reusable_rejects_mismatched_existing_trainer_contract(tmp_path):
    checkpoint_path = tmp_path / "line_graph_dagformer.pt"
    metrics_path = tmp_path / "line_graph_dagformer_metrics.json"
    feature_bank_identity = {
        "feature_bank_root": "/tmp/fb",
        "benchmark": "interpbench",
        "case_ids": ["3"],
        "case_manifest_hashes": {"3": "hash-3"},
        "combined_sha256": "combined",
    }
    trainer_config = {
        "seed": 0,
        "resolved_max_steps": 128,
        "resolved_hparams": {"learning_rate": 1e-3, "top_k": 8},
        "alignment_input_dim": 32,
        "hpo_selection": {"backend": "dagformer"},
        "feature_bank_identity": feature_bank_identity,
        "modular_selection": default_modular_pipeline_selection().to_dict(),
        "svd_processing": SUPPORTED_PERSISTED_SVD_PROCESSING_VALUE,
    }
    _write_checkpoint_artifact(
        checkpoint_path,
        case_ids=["3"],
        hpo_selection={"backend": "dagformer"},
        feature_bank_identity=feature_bank_identity,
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

    with pytest.raises(ValueError, match="refuses to overwrite mismatched existing run artifacts"):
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
            feature_bank_identity=feature_bank_identity,
            trainer_contract={
                "seed": 1,
                "resolved_max_steps": 128,
                "resolved_hparams": {"learning_rate": 1e-3, "top_k": 8},
                "alignment_input_dim": 32,
            },
            surface="test surface",
        )
