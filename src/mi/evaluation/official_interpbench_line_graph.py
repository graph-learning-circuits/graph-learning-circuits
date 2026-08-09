"""Promoted line-graph predictions for the official InterpBench evaluator."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
import hashlib
from pathlib import Path
from typing import Mapping

import torch

from mi.data.feature_bank import atomic_torch_save
from mi.data.line_graph_feature_bank import FeatureBankCaseStore, LineGraphSplit
from mi.evaluation.official_interpbench_evaluation import (
    OfficialInterpBenchScoreVector,
    ordered_raw_edge_identities,
)
from mi.evaluation.runtime_timing import (
    PREDICTION_STAGE,
    SUPPORT_FEATURE_STAGE,
    RuntimeTimingRecorder,
)
from mi.graphs.raw_graph_artifact import (
    RawGraphArtifact,
    coerce_raw_graph_artifact,
    raw_graph_artifact_hash,
    validate_raw_graph_artifact,
)
from mi.importance.learned.backends.directed_graph_adapter import (
    DIRGNN_CONVOLUTION_GRAPHCONV,
    normalize_dirgnn_convolution,
)
from mi.importance.modular_pipeline import (
    GRAPH_LEARNING_DAGFORMER,
    GRAPH_LEARNING_DIRGNN,
)
from mi.importance.training.line_graph_experiment import (
    LineGraphBackendSetup,
    current_dirgnn_operator_contract,
    preflight_support_pool_contracts,
    require_line_graph_setup_launch_ready,
    resolve_support_pool_top_k,
)
from scripts.line_graph.log_post_hpo_contract import promotion_metadata


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def raw_graph_payload(raw_graph: RawGraphArtifact) -> dict[str, object]:
    """Serialize one typed graph into the canonical tensor-only payload."""
    validate_raw_graph_artifact(raw_graph)
    return {
        "edge_index": raw_graph.edge_index.detach().cpu(),
        "ground_truth_mask": (
            None
            if raw_graph.ground_truth_mask is None
            else raw_graph.ground_truth_mask.detach().cpu()
        ),
        "node_names": list(raw_graph.node_names),
        "edge_records": [
            {
                "edge_idx": record.edge_idx,
                "src_idx": record.src_idx,
                "dst_idx": record.dst_idx,
                "src_name": record.src_name,
                "dst_name": record.dst_name,
                "src_module_name": record.src_module_name,
                "dst_module_name": record.dst_module_name,
                "src_head_idx": record.src_head_idx,
                "dst_head_idx": record.dst_head_idx,
                "seq_idx": record.seq_idx,
                "src_state_kind": record.src_state_kind,
                "src_vocab_size": record.src_vocab_size,
                "src_pos_size": record.src_pos_size,
                "write_matrix": record.write_matrix.detach().cpu(),
                "read_matrix": record.read_matrix.detach().cpu(),
            }
            for record in raw_graph.edge_records
        ],
        "num_nodes": raw_graph.num_nodes,
        "num_edges": raw_graph.num_edges,
    }


def persist_raw_graph_artifact(raw_graph: RawGraphArtifact, path: Path) -> Path:
    """Persist one raw graph once and reject incompatible existing content."""
    expected_hash = raw_graph_artifact_hash(raw_graph)
    if path.exists():
        try:
            observed_payload = torch.load(path, map_location="cpu", weights_only=True)
            observed = coerce_raw_graph_artifact(observed_payload)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            raise ValueError(f"Existing raw graph is unreadable: {path}.") from exc
        if raw_graph_artifact_hash(observed) != expected_hash:
            raise ValueError(f"Existing raw graph differs from the prediction: {path}.")
        return path
    return atomic_torch_save(path, raw_graph_payload(raw_graph))


def expected_line_graph_prediction_provenance(
    *,
    plan: Mapping[str, object],
    row: Mapping[str, object],
    checkpoint_sha256: str,
    feature_identity: Mapping[str, object],
) -> dict[str, object]:
    """Return the exact plan-bound provenance for one official score vector."""
    science = plan.get("science_identity")
    execution = plan.get("execution_identity")
    if not isinstance(science, Mapping) or not isinstance(execution, Mapping):
        raise ValueError("Post-HPO plan lacks science or execution identity.")
    feature_contract = execution.get("feature_contract")
    if not isinstance(feature_contract, Mapping):
        raise ValueError("Post-HPO plan lacks its feature contract.")
    selected_config = row.get("selected_hpo_row")
    if not isinstance(selected_config, Mapping) or not isinstance(
        selected_config.get("config"), Mapping
    ):
        raise ValueError("Post-HPO row lacks its selected configuration.")
    manifest = science.get("manifest")
    profile_binding = (
        manifest.get("hpo_profile") if isinstance(manifest, Mapping) else None
    )
    if not isinstance(profile_binding, Mapping):
        raise ValueError("Post-HPO plan lacks its HPO profile binding.")
    if not feature_identity:
        raise ValueError("Official learned prediction requires feature identity.")
    provenance = {
        "procedure_id": f"line_graph/{row['arm_name']}",
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_format": "line_graph_run",
        "checkpoint_schema_version": "1",
        "training_seed": row["seed"],
        "hpo_profile": science["hpo_profile"],
        "hpo_profile_binding": dict(profile_binding),
        "manifest": science["manifest"],
        "freeze": science["freeze"],
        "data_contract": science["data_contract"],
        "producer_source_checkout": science["producer_source_checkout"],
        "consumer_source_checkout": science["consumer_source_checkout"],
        "task_index": row["task_index"],
        "arm_index": row["arm_index"],
        "arm_sha256": row["arm_sha256"],
        "arm_name": row["arm_name"],
        "backend": row["backend"],
        "selected_config_idx": row["selected_config_idx"],
        "selected_common_step": row["selected_common_step"],
        "modular_selection": row["modular_selection"],
        "operator": row["operator"],
        "operator_config": dict(selected_config["config"]),
        "feature_source": feature_contract["feature_source"],
        "feature_identity": dict(feature_identity),
        "support_split": "val",
        "support_example_count": feature_contract[
            "official_eval_example_count"
        ],
    }
    if "hpo_selection_evidence" in row:
        promotion = promotion_metadata(plan, row)
        provenance.update(
            {
                "hpo_packet_evidence": promotion["hpo_packet_evidence"],
                "hpo_selection_evidence": promotion[
                    "hpo_selection_evidence"
                ],
            }
        )
    else:
        provenance.update(
            {
                "hpo_summary_file_sha256": row[
                    "hpo_summary_file_sha256"
                ],
                "hpo_best_config_file_sha256": row[
                    "hpo_best_config_file_sha256"
                ],
            }
        )
    return provenance


def require_line_graph_prediction_provenance(
    checkpoint_payload: Mapping[str, object],
    *,
    checkpoint_path: Path,
    plan: Mapping[str, object],
    row: Mapping[str, object],
    feature_identity: Mapping[str, object],
) -> dict[str, object]:
    """Validate one promoted checkpoint before official prediction."""
    science = plan.get("science_identity")
    execution = plan.get("execution_identity")
    if not isinstance(science, Mapping) or not isinstance(execution, Mapping):
        raise ValueError("Post-HPO plan lacks science or execution identity.")
    if checkpoint_payload.get("checkpoint_policy") != "best":
        raise ValueError("Official LoG evaluation requires a best-policy checkpoint.")
    trainer = checkpoint_payload.get("trainer_config")
    if not isinstance(trainer, Mapping):
        raise ValueError("Promoted checkpoint lacks trainer_config metadata.")
    expected_promotion = promotion_metadata(plan, row)
    training_seed = trainer.get("seed")
    if isinstance(training_seed, bool) or not isinstance(training_seed, int):
        raise ValueError("Promoted checkpoint lacks an exact integer training seed.")
    if (
        trainer.get("log_post_hpo_promotion") != expected_promotion
        or trainer.get("hpo_selection") != row.get("selected_hpo_row")
        or trainer.get("hpo_selection_source") != "parent_checkout"
        or trainer.get("source_checkout")
        != science.get("consumer_source_checkout")
        or training_seed != row.get("seed")
        or checkpoint_payload.get("backend") != row.get("backend")
        or checkpoint_payload.get("modular_selection") != row.get("modular_selection")
    ):
        raise ValueError(
            "Promoted checkpoint does not match its arm, seed, and HPO winner."
        )
    feature_contract = execution.get("feature_contract")
    if not isinstance(feature_contract, Mapping):
        raise ValueError("Post-HPO plan lacks its feature contract.")
    if not feature_identity:
        raise ValueError("Official learned prediction requires feature identity.")
    return expected_line_graph_prediction_provenance(
        plan=plan,
        row=row,
        checkpoint_sha256=_sha256_file(checkpoint_path),
        feature_identity=feature_identity,
    )


def _require_setup_identity(
    setup: LineGraphBackendSetup,
    *,
    row: Mapping[str, object],
) -> None:
    require_line_graph_setup_launch_ready(setup)
    modular_selection = (
        None if setup.modular_selection is None else setup.modular_selection.to_dict()
    )
    if setup.backend != row.get("backend") or modular_selection != row.get(
        "modular_selection"
    ):
        raise ValueError("Runtime line-graph setup differs from the promoted arm.")
    selected_row = row.get("selected_hpo_row")
    selected_config = (
        selected_row.get("config") if isinstance(selected_row, Mapping) else None
    )
    if not isinstance(selected_config, Mapping):
        raise ValueError("Promoted row lacks its operator configuration.")
    if setup.backend == GRAPH_LEARNING_DAGFORMER:
        direct_selection = "hpo_selection_evidence" in row
        contract = setup.dagformer_operator_contract
        if not isinstance(contract, Mapping):
            raise ValueError("Promoted DAGformer setup lacks its operator contract.")
        if row.get("operator") == "dagformer_candidate_a":
            projection = contract.get("projection_manifest")
            if (
                contract.get("candidate") != "A"
                or contract.get("attention_backend") != "factorized"
                or contract.get("random_feature_rank") != 30
                or contract.get("projection_seed") != 0
                or contract.get("numerical_stabilizer") != 1e-6
                or contract.get("dagformer_tau") != 1.0
                or contract.get("use_bn") is not True
                or contract.get("use_gumbel") is not False
                or not isinstance(projection, Mapping)
                or (
                    not direct_selection
                    and projection.get("manifest_sha256")
                    != selected_config.get(
                        "log_study_projection_manifest_sha256"
                    )
                )
                or (
                    direct_selection
                    and "log_study_projection_manifest_sha256"
                    in selected_config
                )
                or selected_config.get("dagformer_tau") != 1.0
            ):
                raise ValueError(
                    "Promoted DAGformer setup is not factorized Candidate A."
                )
        elif row.get("operator") == "quadratic":
            if (
                contract.get("attention_backend") != "quadratic"
                or contract.get("projection_manifest") is not None
                or contract.get("dagformer_tau") is not None
                or selected_config.get("dagformer_attention_backend")
                != "quadratic"
                or "log_study_projection_manifest_sha256"
                in selected_config
                or "dagformer_tau" in selected_config
            ):
                raise ValueError(
                    "Promoted DAGformer setup is not the quadratic operator."
                )
        else:
            raise ValueError("Promoted DAGformer row has an unknown operator.")
    elif setup.backend == GRAPH_LEARNING_DIRGNN:
        if setup.dagformer_operator_contract is not None:
            raise ValueError(
                "Promoted DirGNN setup carries a DAGformer operator contract."
            )
        convolution = normalize_dirgnn_convolution(
            selected_config.get(
                "dirgnn_convolution",
                DIRGNN_CONVOLUTION_GRAPHCONV,
            )
        )
        if (
            setup.dirgnn_operator_contract
            != current_dirgnn_operator_contract(convolution)
        ):
            raise ValueError(
                "Promoted DirGNN setup does not match its selected operator."
            )
    else:
        raise ValueError("Promoted row has an unknown line-graph backend.")


def predict_official_interpbench_score_vector(
    *,
    setup: LineGraphBackendSetup,
    checkpoint_payload: Mapping[str, object],
    checkpoint_path: Path,
    store: FeatureBankCaseStore,
    plan: Mapping[str, object],
    row: Mapping[str, object],
    device: str,
    eval_example_count: int,
    support_materialize_batch_size: int,
    feature_identity: Mapping[str, object],
    timing: RuntimeTimingRecorder | None = None,
) -> tuple[RawGraphArtifact, OfficialInterpBenchScoreVector]:
    """Predict one complete ordered raw-edge score vector on GPU."""
    if device != "cuda:0":
        raise ValueError("Official LoG prediction requires device cuda:0.")
    if store.manifest.benchmark != "interpbench":
        raise ValueError("Official LoG prediction requires an InterpBench store.")
    execution = plan.get("execution_identity")
    feature_contract = (
        execution.get("feature_contract") if isinstance(execution, Mapping) else None
    )
    if not isinstance(feature_contract, Mapping):
        raise ValueError("Post-HPO plan lacks its feature contract.")
    if (
        eval_example_count != feature_contract.get("official_eval_example_count")
        or support_materialize_batch_size
        != feature_contract.get("runtime_feature_batch_size")
    ):
        raise ValueError("Official support materialization differs from the plan.")
    _require_setup_identity(setup, row=row)
    prediction = require_line_graph_prediction_provenance(
        checkpoint_payload,
        checkpoint_path=checkpoint_path,
        plan=plan,
        row=row,
        feature_identity=feature_identity,
    )
    support_stage = (
        timing.stage(SUPPORT_FEATURE_STAGE) if timing is not None else nullcontext()
    )
    with support_stage:
        preflight_support_pool_contracts(
            {store.manifest.case_id: store},
            splits=(LineGraphSplit.VAL,),
            interpbench_eval_example_count=eval_example_count,
            device=device,
        )
        support_top_k = resolve_support_pool_top_k(
            feature_alignment_spec=setup.feature_alignment_spec,
            top_k=setup.top_k,
        )
        episode = store.load_support_episode(
            LineGraphSplit.VAL,
            alignment_spec=setup.feature_alignment_spec,
            top_k=support_top_k,
            device=device,
            graph_connectivity=setup.graph_connectivity,
            materialize_complete_dag=setup.materialize_complete_dag,
            interpbench_eval_example_count=eval_example_count,
            support_materialize_batch_size=support_materialize_batch_size,
        )
    prediction_stage = (
        timing.stage(PREDICTION_STAGE) if timing is not None else nullcontext()
    )
    with prediction_stage:
        setup.model.to(device)
        setup.model.eval()
        with torch.no_grad():
            scores = setup.predict_fn(
                setup.model,
                episode,
                support_reduce=setup.support_reduce,
            ).detach().cpu()
    raw_graph = store.load_raw_graph()
    if scores.ndim != 1 or scores.numel() != raw_graph.num_edges:
        raise ValueError(
            "Learned prediction must contain one score for every raw edge; "
            f"shape={tuple(scores.shape)} expected=({raw_graph.num_edges},)."
        )
    if not torch.is_floating_point(scores) or not bool(torch.isfinite(scores).all()):
        raise ValueError("Learned prediction contains non-finite scores.")
    return raw_graph, OfficialInterpBenchScoreVector(
        case_id=store.manifest.case_id,
        scores=scores,
        ordered_edge_identities=ordered_raw_edge_identities(raw_graph),
        expected_raw_graph_hash=raw_graph_artifact_hash(raw_graph),
        expected_structure_hash=raw_graph_artifact_hash(
            replace(raw_graph, ground_truth_mask=None)
        ),
        prediction_provenance=prediction,
    )


__all__ = [
    "expected_line_graph_prediction_provenance",
    "persist_raw_graph_artifact",
    "predict_official_interpbench_score_vector",
    "raw_graph_payload",
    "require_line_graph_prediction_provenance",
]
