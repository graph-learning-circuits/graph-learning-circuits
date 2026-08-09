from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mi.evaluation import official_interpbench_line_graph as line_graph
from mi.evaluation.official_interpbench_evaluation import (
    _validate_prediction_provenance,
)
from mi.evaluation.official_interpbench_line_graph import (
    persist_raw_graph_artifact,
    raw_graph_payload,
    require_line_graph_prediction_provenance,
)
from mi.evaluation.runtime_timing import (
    METRICS_STAGE,
    PREDICTION_STAGE,
    SUPPORT_FEATURE_STAGE,
    RuntimeTimingRecorder,
)
from mi.graphs.raw_graph_artifact import (
    RawGraphArtifact,
    RawGraphEdgeRecord,
    coerce_raw_graph_artifact,
    raw_graph_artifact_hash,
)
from scripts.line_graph.log_post_hpo_contract import promotion_metadata
from scripts.line_graph import evaluate_log_interpbench_checkpoint as evaluation_cli


def _raw_graph() -> RawGraphArtifact:
    record = RawGraphEdgeRecord(
        edge_idx=0,
        src_idx=0,
        dst_idx=1,
        src_name="src",
        dst_name="dst",
        src_module_name="src.module",
        dst_module_name="dst.module",
        src_head_idx=None,
        dst_head_idx=0,
        write_matrix=torch.eye(2),
        read_matrix=torch.eye(2),
    )
    return RawGraphArtifact(
        edge_index=torch.tensor([[0], [1]], dtype=torch.long),
        ground_truth_mask=torch.tensor([1.0], dtype=torch.float32),
        node_names=("src", "dst"),
        edge_records=(record,),
        num_nodes=2,
        num_edges=1,
    )


def _plan_row() -> tuple[dict[str, object], dict[str, object]]:
    source_checkout = {
        "git": {
            "available": True,
            "commit": "a" * 40,
            "dirty": False,
        },
        "source_tree_digest": {
            "algorithm": "sha256",
            "sha256": "b" * 64,
        },
    }
    profile_binding = {
        "name": "screening",
        "rows_per_arm": 18,
        "fold_count": 5,
        "row_indices_sha256": "1" * 64,
        "row_table_sha256": "2" * 64,
        "fold_membership_sha256": "3" * 64,
        "profile_sha256": "4" * 64,
    }
    selected_row = {
        "backend": "dirgnn",
        "config_idx": 7,
        "selected_common_step": 250,
        "config": {"backend": "dirgnn", "log_study_arm_name": "arm"},
    }
    row = {
        "task_index": 3,
        "arm_index": 0,
        "arm_sha256": "c" * 64,
        "arm_name": "arm",
        "backend": "dirgnn",
        "seed": 3,
        "selected_hpo_row": selected_row,
        "selected_config_idx": 7,
        "selected_common_step": 250,
        "hpo_summary_file_sha256": "5" * 64,
        "hpo_best_config_file_sha256": "6" * 64,
        "modular_selection": {
            "feature_creation": "raw_features",
            "svd_processing": "no_svd",
            "feature_alignment": "feature_attention",
            "graph_transformation": "line_digraph",
            "graph_learning": "dirgnn",
            "graph_connectivity": "observed_connectivity",
        },
        "operator": "dirgnn",
    }
    plan = {
        "hpo_evidence": {"kind": "finalized_arms"},
        "science_identity": {
            "hpo_profile": "screening",
            "manifest": {"hpo_profile": profile_binding},
            "freeze": {"sha256": "8" * 64},
            "data_contract": {"resolved_cv": {"identity_sha256": "9" * 64}},
            "producer_source_checkout": source_checkout,
            "consumer_source_checkout": source_checkout,
        },
        "execution_identity": {
            "feature_contract": {
                "feature_source": "runtime",
                "official_eval_example_count": 100,
                "runtime_feature_batch_size": 8,
            }
        },
    }
    return plan, row


def test_raw_graph_serialization_round_trips_exactly(tmp_path: Path) -> None:
    graph = _raw_graph()
    payload = raw_graph_payload(graph)
    restored = coerce_raw_graph_artifact(payload)
    assert raw_graph_artifact_hash(restored) == raw_graph_artifact_hash(graph)
    path = persist_raw_graph_artifact(graph, tmp_path / "raw.pt")
    assert path.is_file()
    assert persist_raw_graph_artifact(graph, path) == path


def test_prediction_provenance_binds_plan_arm_seed_and_winner(tmp_path: Path) -> None:
    plan, row = _plan_row()
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    checkpoint_payload = {
        "checkpoint_policy": "best",
        "backend": row["backend"],
        "modular_selection": row["modular_selection"],
        "trainer_config": {
            "seed": row["seed"],
            "source_checkout": plan["science_identity"][
                "consumer_source_checkout"
            ],
            "hpo_selection": row["selected_hpo_row"],
            "hpo_selection_source": "parent_checkout",
            "log_post_hpo_promotion": promotion_metadata(plan, row),
        },
    }
    provenance = require_line_graph_prediction_provenance(
        checkpoint_payload,
        checkpoint_path=checkpoint,
        plan=plan,
        row=row,
        feature_identity={"combined_sha256": "8" * 64},
    )
    assert provenance["procedure_id"] == "line_graph/arm"
    assert provenance["training_seed"] == 3
    assert provenance["task_index"] == 3
    assert provenance["arm_sha256"] == "c" * 64
    assert provenance["selected_common_step"] == 250
    assert "hpo_completion_file_sha256" not in provenance
    assert provenance["hpo_profile_binding"]["name"] == "screening"
    assert provenance["checkpoint_schema_version"] == "1"
    assert _validate_prediction_provenance(provenance) == provenance


def test_prediction_provenance_binds_direct_fold_evidence(
    tmp_path: Path,
) -> None:
    plan, row = _plan_row()
    plan["hpo_evidence"] = {
        "kind": "direct_arm_selections",
        "packet_path": "/hpo/packet.json",
        "packet_file_sha256": "a" * 64,
        "packet_sha256": "b" * 64,
        "hpo_profile": "screening",
    }
    direct_row = copy.deepcopy(row)
    direct_row.pop("hpo_summary_file_sha256")
    direct_row.pop("hpo_best_config_file_sha256")
    direct_row["hpo_selection_evidence"] = {
        "arm_name": row["arm_name"],
        "config_idx": row["selected_config_idx"],
        "selected_common_step": row["selected_common_step"],
        "fold_results": [{"result_file_sha256": "b" * 64}],
    }
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    checkpoint_payload = {
        "checkpoint_policy": "best",
        "backend": direct_row["backend"],
        "modular_selection": direct_row["modular_selection"],
        "trainer_config": {
            "seed": direct_row["seed"],
            "source_checkout": plan["science_identity"][
                "consumer_source_checkout"
            ],
            "hpo_selection": direct_row["selected_hpo_row"],
            "hpo_selection_source": "parent_checkout",
            "log_post_hpo_promotion": promotion_metadata(plan, direct_row),
        },
    }

    provenance = require_line_graph_prediction_provenance(
        checkpoint_payload,
        checkpoint_path=checkpoint,
        plan=plan,
        row=direct_row,
        feature_identity={"combined_sha256": "8" * 64},
    )
    assert provenance["hpo_packet_evidence"] == {
        key: plan["hpo_evidence"][key]
        for key in (
            "kind",
            "packet_path",
            "packet_file_sha256",
            "packet_sha256",
            "hpo_profile",
        )
    }
    assert provenance["hpo_selection_evidence"] == direct_row[
        "hpo_selection_evidence"
    ]
    assert "hpo_summary_file_sha256" not in provenance
    assert "hpo_best_config_file_sha256" not in provenance


def test_direct_prediction_uses_the_checkpoint_projection_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _plan, row = _plan_row()
    direct_row = copy.deepcopy(row)
    direct_row["backend"] = "dagformer"
    direct_row["operator"] = "dagformer_candidate_a"
    direct_row["modular_selection"]["graph_learning"] = "dagformer"
    direct_row["selected_hpo_row"]["config"] = {
        "backend": "dagformer",
        "dagformer_tau": 1.0,
        "log_study_arm_name": "arm",
    }
    direct_row["hpo_selection_evidence"] = {"fold_results": []}
    realized_projection = "a" * 64
    setup = SimpleNamespace(
        backend="dagformer",
        modular_selection=SimpleNamespace(
            to_dict=lambda: direct_row["modular_selection"]
        ),
        dagformer_operator_contract={
            "candidate": "A",
            "attention_backend": "factorized",
            "random_feature_rank": 30,
            "projection_seed": 0,
            "numerical_stabilizer": 1e-6,
            "dagformer_tau": 1.0,
            "use_bn": True,
            "use_gumbel": False,
            "projection_manifest": {
                "manifest_sha256": realized_projection,
            },
        },
    )
    monkeypatch.setattr(
        line_graph,
        "require_line_graph_setup_launch_ready",
        lambda _setup: None,
    )

    line_graph._require_setup_identity(setup, row=direct_row)

    direct_row["selected_hpo_row"]["config"][
        "log_study_projection_manifest_sha256"
    ] = realized_projection
    with pytest.raises(ValueError, match="not factorized Candidate A"):
        line_graph._require_setup_identity(setup, row=direct_row)

    direct_row.pop("hpo_selection_evidence")
    line_graph._require_setup_identity(setup, row=direct_row)
    direct_row["selected_hpo_row"]["config"][
        "log_study_projection_manifest_sha256"
    ] = "b" * 64
    with pytest.raises(ValueError, match="not factorized Candidate A"):
        line_graph._require_setup_identity(setup, row=direct_row)


def test_gcn_prediction_rejects_graphconv_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _plan, row = _plan_row()
    gcn_row = copy.deepcopy(row)
    gcn_row["operator"] = "dirgnn_gcn"
    gcn_row["selected_hpo_row"]["config"]["dirgnn_convolution"] = "gcn"
    setup = SimpleNamespace(
        backend="dirgnn",
        modular_selection=SimpleNamespace(
            to_dict=lambda: gcn_row["modular_selection"]
        ),
        dirgnn_operator_contract=line_graph.current_dirgnn_operator_contract(
            "gcn"
        ),
        dagformer_operator_contract=None,
    )
    monkeypatch.setattr(
        line_graph,
        "require_line_graph_setup_launch_ready",
        lambda _setup: None,
    )

    line_graph._require_setup_identity(setup, row=gcn_row)
    setup.dirgnn_operator_contract = line_graph.current_dirgnn_operator_contract(
        "graphconv"
    )
    with pytest.raises(ValueError, match="does not match its selected operator"):
        line_graph._require_setup_identity(setup, row=gcn_row)


def test_prediction_rejects_unknown_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _plan, row = _plan_row()
    unknown_row = copy.deepcopy(row)
    unknown_row["backend"] = "unknown"
    unknown_row["modular_selection"]["graph_learning"] = "unknown"
    setup = SimpleNamespace(
        backend="unknown",
        modular_selection=SimpleNamespace(
            to_dict=lambda: unknown_row["modular_selection"]
        ),
    )
    monkeypatch.setattr(
        line_graph,
        "require_line_graph_setup_launch_ready",
        lambda _setup: None,
    )

    with pytest.raises(ValueError, match="unknown line-graph backend"):
        line_graph._require_setup_identity(setup, row=unknown_row)


def test_quadratic_prediction_rejects_factorized_operator_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _plan, row = _plan_row()
    quadratic_row = copy.deepcopy(row)
    quadratic_row["backend"] = "dagformer"
    quadratic_row["operator"] = "quadratic"
    quadratic_row["modular_selection"]["graph_learning"] = "dagformer"
    quadratic_row["selected_hpo_row"]["backend"] = "dagformer"
    quadratic_row["selected_hpo_row"]["config"] = {
        "backend": "dagformer",
        "dagformer_attention_backend": "quadratic",
        "log_study_arm_name": "arm",
    }
    setup = SimpleNamespace(
        backend="dagformer",
        modular_selection=SimpleNamespace(
            to_dict=lambda: quadratic_row["modular_selection"]
        ),
        dagformer_operator_contract={
            "attention_backend": "quadratic",
        },
    )
    monkeypatch.setattr(
        line_graph,
        "require_line_graph_setup_launch_ready",
        lambda _setup: None,
    )

    line_graph._require_setup_identity(setup, row=quadratic_row)

    quadratic_row["selected_hpo_row"]["config"]["dagformer_tau"] = 1.0
    with pytest.raises(ValueError, match="not the quadratic operator"):
        line_graph._require_setup_identity(setup, row=quadratic_row)
    quadratic_row["selected_hpo_row"]["config"].pop("dagformer_tau")
    setup.dagformer_operator_contract["projection_manifest"] = {
        "manifest_sha256": "a" * 64
    }
    with pytest.raises(ValueError, match="not the quadratic operator"):
        line_graph._require_setup_identity(setup, row=quadratic_row)


def test_prediction_provenance_rejects_boolean_seed(tmp_path: Path) -> None:
    plan, row = _plan_row()
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    checkpoint_payload = {
        "checkpoint_policy": "best",
        "backend": row["backend"],
        "modular_selection": row["modular_selection"],
        "trainer_config": {
            "seed": True,
            "source_checkout": plan["science_identity"][
                "consumer_source_checkout"
            ],
            "hpo_selection": row["selected_hpo_row"],
            "hpo_selection_source": "parent_checkout",
            "log_post_hpo_promotion": promotion_metadata(plan, row),
        },
    }
    with pytest.raises(ValueError, match="exact integer training seed"):
        require_line_graph_prediction_provenance(
            checkpoint_payload,
            checkpoint_path=checkpoint,
            plan=plan,
            row=row,
            feature_identity={"combined_sha256": "8" * 64},
        )


@pytest.mark.parametrize(
    "tamper",
    ("checkpoint_producer", "arm", "config"),
)
def test_prediction_provenance_rejects_tampered_checkpoint_binding(
    tmp_path: Path,
    tamper: str,
) -> None:
    plan, row = _plan_row()
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    checkpoint_payload = {
        "checkpoint_policy": "best",
        "backend": row["backend"],
        "modular_selection": row["modular_selection"],
        "trainer_config": {
            "seed": row["seed"],
            "source_checkout": plan["science_identity"][
                "consumer_source_checkout"
            ],
            "hpo_selection": row["selected_hpo_row"],
            "hpo_selection_source": "parent_checkout",
            "log_post_hpo_promotion": promotion_metadata(plan, row),
        },
    }
    if tamper == "checkpoint_producer":
        checkpoint_payload["trainer_config"]["source_checkout"] = {
            "git": {
                "available": True,
                "commit": "f" * 40,
                "dirty": False,
            },
            "source_tree_digest": {
                "algorithm": "sha256",
                "sha256": "e" * 64,
            },
        }
    elif tamper == "arm":
        checkpoint_payload["backend"] = "dagformer"
    else:
        checkpoint_payload["trainer_config"]["hpo_selection"] = {
            **row["selected_hpo_row"],
            "config_idx": 8,
        }

    with pytest.raises(
        ValueError,
        match="does not match its arm, seed, and HPO winner",
    ):
        require_line_graph_prediction_provenance(
            checkpoint_payload,
            checkpoint_path=checkpoint,
            plan=plan,
            row=row,
            feature_identity={"combined_sha256": "8" * 64},
        )


def test_evaluation_cli_is_checkpoint_level_not_case_level(tmp_path: Path) -> None:
    args = evaluation_cli.build_parser().parse_args(
        [
            "--plan", str(tmp_path / "plan.json"),
            "--task-index", "0",
            "--checkpoint", str(tmp_path / "checkpoint.pt"),
            "--output-dir", str(tmp_path / "results"),
            "--raw-graph-dir", str(tmp_path / "raw"),
            "--model-cache-dir", str(tmp_path / "models"),
            "--support-materialize-batch-size", "8",
        ]
    )
    assert args.task_index == 0
    assert not hasattr(args, "case_id")


def test_prediction_records_support_materialization_and_prediction_stages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, row = _plan_row()
    raw_graph = _raw_graph()
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    store = SimpleNamespace(
        manifest=SimpleNamespace(benchmark="interpbench", case_id="3"),
        load_support_episode=lambda *_args, **_kwargs: object(),
        load_raw_graph=lambda: raw_graph,
    )
    setup = SimpleNamespace(
        model=torch.nn.Identity(),
        feature_alignment_spec=None,
        top_k=None,
        graph_connectivity="observed_connectivity",
        materialize_complete_dag=True,
        support_reduce="mean",
        predict_fn=lambda *_args, **_kwargs: torch.tensor([0.5]),
    )
    monkeypatch.setattr(line_graph, "_require_setup_identity", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        line_graph,
        "require_line_graph_prediction_provenance",
        lambda *_args, **_kwargs: {"procedure_id": "line_graph/arm"},
    )
    monkeypatch.setattr(
        line_graph,
        "preflight_support_pool_contracts",
        lambda *_args, **_kwargs: None,
    )
    timing = RuntimeTimingRecorder()

    observed_graph, observed_scores = line_graph.predict_official_interpbench_score_vector(
        setup=setup,
        checkpoint_payload={},
        checkpoint_path=checkpoint,
        store=store,
        plan=plan,
        row=row,
        device="cuda:0",
        eval_example_count=100,
        support_materialize_batch_size=8,
        feature_identity={"combined_sha256": "8" * 64},
        timing=timing,
    )

    assert observed_graph is raw_graph
    assert observed_scores.scores.tolist() == [0.5]
    assert set(timing.to_dict()["stages"]) == {
        SUPPORT_FEATURE_STAGE,
        PREDICTION_STAGE,
    }


def test_evaluation_stage_timing_keeps_outer_interval_separate(
    tmp_path: Path,
) -> None:
    case_timings = {
        "3": {
            "outer_elapsed_s": 7.0,
            "runtime_case_materialization": {
                "schema_version": 1,
                "total_s": 2.0,
                "stages": {"runtime_case_materialization_s": 2.0},
                "metadata": {
                    "materialization_count": 1,
                    "cache_hit_count": 1,
                },
            },
            "prediction_evaluation": {
                "schema_version": 1,
                "total_s": 4.0,
                "stages": {
                    SUPPORT_FEATURE_STAGE: 2.0,
                    PREDICTION_STAGE: 1.0,
                    METRICS_STAGE: 1.0,
                },
                "metadata": {"case_id": "3"},
            },
        }
    }
    payload = evaluation_cli._write_stage_timing(
        tmp_path,
        outer_elapsed_s=9.0,
        row={"task_index": 4, "arm_name": "arm", "seed": 2},
        case_timings=case_timings,
    )

    lines = (tmp_path / evaluation_cli.STAGE_TIMING_FILENAME).read_text(
        encoding="utf-8"
    ).splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == payload
    assert payload["outer_elapsed_s"] == 9.0
    assert payload["outer_interval"] == (
        "main_entry_through_paper_16_evaluation"
    )
    assert payload["runtime_case_materialization"]["total_s"] == 2.0
    assert payload["prediction_evaluation"]["total_s"] == 4.0
