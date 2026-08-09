from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from scripts.line_graph import log_post_hpo_contract as contract
from scripts.line_graph.launch_log_hpo import (
    COMPONENT_DIRGNN_GCN_CONFIG_INDICES,
)

_REAL_ENUMERATE_LOG_HPO_CONFIGS = (
    contract.enumerate_line_graph_log_hpo_configs
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def _lightweight_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep contract tests independent of the training runtime."""

    def enumerate_configs(arm_name: str) -> tuple[dict[str, object], ...]:
        manifest = contract.load_log_study_manifest()
        arm = manifest.arm(arm_name)
        arm_binding = manifest.arm_binding(arm)
        return tuple(
            {
                "backend": arm.grid,
                "log_study_arm_name": arm_name,
                "log_study_manifest_sha256": manifest.file_sha256,
                "log_study_arm_sha256": arm.row_sha256,
                "log_study_operator_contract_sha256": arm_binding[
                    "operator_contract_sha256"
                ],
                "config_idx": config_idx,
                **manifest.hpo_config(arm),
                **(
                    {
                        "dagformer_attention_backend": "factorized",
                        "dagformer_tau": 1.0,
                        "log_study_projection_manifest_sha256": "d" * 64,
                    }
                    if arm.operator == "dagformer_candidate_a"
                    else (
                        {"dagformer_attention_backend": "quadratic"}
                        if arm.operator == "quadratic"
                        else {}
                    )
                ),
            }
            for config_idx in range(96)
        )

    monkeypatch.setattr(
        contract,
        "enumerate_line_graph_log_hpo_configs",
        enumerate_configs,
    )
    monkeypatch.setattr(
        contract,
        "_current_consumer_source_checkout",
        lambda: _source_checkout("c", "d"),
    )

    def validate_runtime_identity(
        value: object,
        *,
        profile_name: str,
    ) -> None:
        canonical_runtime_data = contract._canonical_profile(profile_name)[
            "resolved_data_contract"
        ]["runtime_data"]
        if value not in (
            {"fixture": "runtime-data"},
            canonical_runtime_data,
        ) or profile_name not in {
            "full",
            "screening",
        }:
            raise contract.LogPostHPOContractError(
                "HPO runtime data differs from the selected profile."
            )

    monkeypatch.setattr(
        contract,
        "_validate_runtime_data_identity",
        validate_runtime_identity,
    )

    def validate_fold_result(
        payload: object,
        *,
        backend: str,
        config_idx: int,
        seed: int,
        fold_index: int,
        protocol: object,
        config: object,
    ) -> bool:
        if not isinstance(payload, dict):
            return False
        return (
            payload.get("backend") == backend
            and payload.get("config_idx") == config_idx
            and payload.get("seed") == seed
            and payload.get("fold_index") == fold_index
            and payload.get("protocol") == protocol
            and payload.get("config") == config
        )

    monkeypatch.setattr(
        contract,
        "line_graph_hpo_fold_result_matches_contract",
        validate_fold_result,
    )


def _source_checkout(commit: str, digest: str) -> dict[str, object]:
    return {
        "git": {
            "available": True,
            "commit": commit * 40,
            "dirty": False,
        },
        "source_tree_digest": {
            "algorithm": "sha256",
            "sha256": digest * 64,
        },
    }


def _write_completion(
    tmp_path: Path,
    *,
    profile_name: str = "screening",
    failed_configs_per_arm: int = 0,
    historical_carriers: bool = False,
    include_noneligible_winners: bool = False,
    selected_arm_indices: tuple[int, ...] | None = None,
) -> Path:
    profile = contract._canonical_profile(profile_name)
    allowed = profile["selected_config_indices_by_backend"]
    winners: list[dict[str, object]] = []
    producer_source = _source_checkout("a", "b")
    manifest_binding = copy.deepcopy(profile["manifest_binding"])
    freeze_binding = copy.deepcopy(profile["freeze_binding"])
    if historical_carriers:
        manifest_binding["manifest_sha256"] = "a" * 64
        freeze_binding["sha256"] = "b" * 64
    if selected_arm_indices is None:
        selected_arms = (
            profile["arms"]
            if include_noneligible_winners
            else profile["promotion_eligible_arms"]
        )
    else:
        selected_arms = [
            profile["arms"][index] for index in selected_arm_indices
        ]
    current_manifest = contract.load_log_study_manifest(
        hpo_profile=profile_name
    )
    total_expected_rows = 0
    for arm_index, arm in enumerate(selected_arms):
        arm_name = str(arm["name"])
        backend = str(arm["grid"])
        component_gcn = (
            selected_arm_indices is not None
            and arm_name in contract.COMPONENT_DIRGNN_GCN_ARM_NAMES
        )
        indices = (
            list(COMPONENT_DIRGNN_GCN_CONFIG_INDICES)
            if component_gcn
            else list(allowed[backend])
        )
        result_search_profile = "screening" if component_gcn else "full"
        total_expected_rows += len(indices)
        arm_configs = contract.enumerate_line_graph_log_hpo_configs(arm_name)
        successful_indices = indices[: len(indices) - failed_configs_per_arm]
        failed_indices = indices[len(indices) - failed_configs_per_arm :]
        results: list[dict[str, object]] = []
        for position, config_idx in enumerate(successful_indices):
            config = copy.deepcopy(arm_configs[config_idx])
            config["log_study_manifest_sha256"] = manifest_binding[
                "manifest_sha256"
            ]
            arm_binding = {
                **manifest_binding,
                "arm_name": arm_name,
                "arm_sha256": arm["arm_sha256"],
                "operator_contract_sha256": config[
                    "log_study_operator_contract_sha256"
                ],
            }
            log_study = {
                "manifest": manifest_binding,
                "arm": arm_binding,
                "operator_contract": current_manifest.operator_contract(
                    arm_name
                ),
                "freeze": freeze_binding,
            }
            if arm["operator"] == "dagformer_candidate_a":
                log_study.update(
                    {
                        "dagformer_tau": config["dagformer_tau"],
                        "projection_manifest_sha256": config[
                            "log_study_projection_manifest_sha256"
                        ],
                    }
                )
            feature_bank_identity = {"fixture": "runtime-data"}
            protocol = {
                "source_checkout": producer_source,
                "feature_bank_identity": feature_bank_identity,
                "log_study": log_study,
                "log_study_sha256": contract.stable_json_sha256(log_study),
            }
            results.append(
                {
                    "backend": backend,
                    "search_profile": result_search_profile,
                    "n_seeds": 1,
                    "observed_seeds": [0],
                    "expected_n_seeds": 1,
                    "is_complete": True,
                    "selection_metric_contract_ok": True,
                    "modular_selection": arm["modular_selection"],
                    "config_idx": config_idx,
                    "config": config,
                    "selected_common_step": 250 + position,
                    "mean_best_metric": 0.9 if position == 0 else 0.1,
                    "source_checkout": producer_source,
                    "feature_bank_identity": feature_bank_identity,
                    "protocol": protocol,
                    "n_folds": int(profile["fold_count"]),
                    "runs": [
                        {
                            "seed": 0,
                            "fold_runs": [
                                {"fold_index": fold_index}
                                for fold_index in range(
                                    int(profile["fold_count"])
                                )
                            ],
                        }
                    ],
                }
            )
        failed_configs = [
            {
                "config_idx": config_idx,
                "folds": [
                    {
                        "fold_index": 0,
                        "error_type": "OutOfMemoryError",
                        "error": "CUDA out of memory",
                        "is_cuda_oom": True,
                    }
                ],
            }
            for config_idx in failed_indices
        ]
        failed_results = [
            {"config_idx": config_idx, "config_state": "failed"}
            for config_idx in failed_indices
        ]
        arm_root = tmp_path / f"arm_{arm_index:02d}"
        arm_root.mkdir(exist_ok=True)
        summary_path = arm_root / "summary.json"
        summary_path.write_text(
            json.dumps(
                {
                    "backend": backend,
                    "search_profile": result_search_profile,
                    "selection_metric": "auroc",
                    "selection_metric_contract_ok": True,
                    "n_configs": len(results),
                    "n_expected_configs": len(indices),
                    "n_missing_configs": 0,
                    "successful_config_count": len(results),
                    "failed_config_count": len(failed_indices),
                    "incomplete_config_count": 0,
                    "observed_config_indices": successful_indices,
                    "failed_config_indices": failed_indices,
                    "incomplete_config_indices": [],
                    "cuda_oom_failed_config_indices": failed_indices,
                    "attempted_config_indices": indices,
                    "missing_config_indices": [],
                    "expected_n_seeds": 1,
                    "all_configs_complete": not failed_indices,
                    "all_configs_terminal": True,
                    "campaign_is_complete": True,
                    "selection_is_complete": True,
                    "results": results,
                    "best_config": results[0],
                    "failed_configs": failed_configs,
                    "failed_result_count": len(failed_results),
                    "failed_results": failed_results,
                }
            ),
            encoding="utf-8",
        )
        best_config_path = arm_root / "best_config.json"
        best_config_path.write_text(
            json.dumps(results[0]),
            encoding="utf-8",
        )
        winners.append(
            {
                "arm_name": arm_name,
                "arm_sha256": arm["arm_sha256"],
                "backend": backend,
                "config_idx": results[0]["config_idx"],
                "config": results[0]["config"],
                "selected_common_step": results[0]["selected_common_step"],
                "mean_best_metric": results[0]["mean_best_metric"],
                "summary_path": str(summary_path),
                "summary_file_sha256": _sha256_file(summary_path),
                "best_config_path": str(best_config_path),
                "best_config_file_sha256": _sha256_file(best_config_path),
                "successful_config_count": len(results),
                "failed_config_count": len(failed_indices),
                "failed_configs": failed_configs,
            }
        )
    arm_count = len(selected_arms)
    fold_count = int(profile["fold_count"])
    completion_path = tmp_path / "hpo_campaign.json"
    completion_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "passed",
                "selection_scope": "per_arm",
                "row_count": total_expected_rows,
                "fold_execution_count": total_expected_rows * fold_count,
                "winner_count": arm_count,
                "successful_config_count": sum(
                    int(winner["successful_config_count"])
                    for winner in winners
                ),
                "failed_config_count": sum(
                    int(winner["failed_config_count"]) for winner in winners
                ),
                "winners": winners,
                "runtime_environment_identity": {"environment": "test"},
                "science": {
                    "source_checkout": producer_source,
                    "manifest": manifest_binding,
                    "freeze": freeze_binding,
                    "data_contract": profile["resolved_data_contract"],
                },
            }
        ),
        encoding="utf-8",
    )
    return completion_path


def _finalized_arm_inputs(
    tmp_path: Path,
    *,
    arm_indices: tuple[int, ...],
) -> list[Path]:
    completion_path = _write_completion(
        tmp_path,
        historical_carriers=not any(index >= 10 for index in arm_indices),
        include_noneligible_winners=any(
            index >= 18 for index in arm_indices
        ),
        selected_arm_indices=arm_indices,
    )
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    profile = contract._canonical_profile("screening")
    return [
        Path(
            next(
                winner
                for winner in completion["winners"]
                if winner["arm_name"] == profile["arms"][index]["name"]
            )["summary_path"]
        )
        for index in arm_indices
    ]


def _write_direct_selection_evidence(
    tmp_path: Path,
    *,
    arm_indices: tuple[int, ...] = (0,),
) -> tuple[Path, list[str]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    completion_root = tmp_path / "completion"
    completion_root.mkdir()
    completion_path = _write_completion(
        completion_root,
        historical_carriers=not any(index >= 12 for index in arm_indices),
    )
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    run_root = (tmp_path / "hpo-run").resolve()
    selections: list[str] = []
    profile = contract._canonical_profile("screening")
    for arm_index in arm_indices:
        arm_name_at_index = profile["arms"][arm_index]["name"]
        winner = next(
            item
            for item in completion["winners"]
            if item["arm_name"] == arm_name_at_index
        )
        summary = json.loads(
            Path(winner["summary_path"]).read_text(encoding="utf-8")
        )
        selected = summary["best_config"]
        arm_name = winner["arm_name"]
        backend = winner["backend"]
        config_idx = winner["config_idx"]
        selected_common_step = winner["selected_common_step"]
        selections.append(
            f"{arm_name}={config_idx}:{selected_common_step}"
        )
        fold_root = (
            run_root
            / "hpo"
            / arm_name
            / "line_graph_hpo"
            / backend
            / "fold_results"
        )
        fold_root.mkdir(parents=True, exist_ok=True)
        for fold_index in range(5):
            fold_path = (
                fold_root
                / f"config_{config_idx:03d}_seed0_fold{fold_index:02d}.json"
            )
            metrics_path = (
                run_root
                / "metrics"
                / arm_name
                / f"config_{config_idx:03d}_seed0_fold{fold_index:02d}.json"
            ).resolve()
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            fold_run = {
                "fold_index": fold_index,
                "metrics_path": str(metrics_path),
                "best_step": selected_common_step,
                "best_metric": 0.9,
                "best_metrics": {"auroc": 0.9},
            }
            fold = {
                **copy.deepcopy(selected),
                "seed": 0,
                "fold_index": fold_index,
                "n_folds": 5,
                "result_path": str(fold_path.resolve()),
                "metrics_path": str(metrics_path),
                "best_step": selected_common_step,
                "best_metric": 0.9,
                "best_metrics": {"auroc": 0.9},
                "fold_run": fold_run,
            }
            metrics_path.write_text(
                json.dumps(
                    {
                        "backend": backend,
                        "metrics_path": str(metrics_path),
                        "component_edge_pipeline_contract": fold.get(
                            "component_edge_pipeline_contract"
                        ),
                        "modular_selection": fold["modular_selection"],
                        "trainer_config": {
                            "config_idx": config_idx,
                            "seed": 0,
                            "protocol": fold["protocol"],
                        },
                        "validation_history": [
                            {
                                "step": selected_common_step,
                                "metrics": {"auroc": 0.9},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            fold_path.write_text(json.dumps(fold), encoding="utf-8")
    packet: dict[str, object] = {
        "schema_version": 1,
        "science": completion["science"],
        "execution": {
            "run_root": str(run_root),
            "run_id": "fixture",
            "launch_root": str((run_root / "launch").resolve()),
            "runtime_environment_identity": {"environment": "fixture"},
        },
    }
    packet["packet_sha256"] = contract.stable_json_sha256(packet)
    packet_path = (tmp_path / "packet.json").resolve()
    packet_path.write_text(json.dumps(packet), encoding="utf-8")
    return packet_path, selections


def _rewrite_completion_winner_set(
    completion_path: Path,
    *,
    arm_indices: tuple[int, ...],
) -> None:
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    winners = [
        completion["winners"][index] for index in arm_indices
    ]
    rows_per_arm = (
        int(winners[0]["successful_config_count"])
        + int(winners[0]["failed_config_count"])
    )
    fold_count = int(completion["fold_execution_count"]) // int(
        completion["row_count"]
    )
    completion["winners"] = winners
    completion["winner_count"] = len(winners)
    completion["row_count"] = len(winners) * rows_per_arm
    completion["fold_execution_count"] = (
        len(winners) * rows_per_arm * fold_count
    )
    completion["successful_config_count"] = sum(
        int(winner["successful_config_count"]) for winner in winners
    )
    completion["failed_config_count"] = sum(
        int(winner["failed_config_count"]) for winner in winners
    )
    completion_path.write_text(json.dumps(completion), encoding="utf-8")


def test_canonical_inventory_and_promotion_seeds() -> None:
    manifest = contract.load_log_study_manifest(hpo_profile="full")
    assert contract.canonical_paper_16_case_ids() == contract.PAPER_16_CASE_IDS
    assert contract.canonical_post_hpo_seeds() == (0, 1, 2, 3, 4)
    assert contract.POST_HPO_COMPONENT_ARM_INDICES == tuple(
        index
        for index, arm in enumerate(manifest.arms)
        if arm.promotion_eligible
    )
    assert contract.EXPECTED_POST_HPO_ARM_COUNT == 18
    assert contract.EXPECTED_CHECKPOINT_COUNT == 90
    assert contract.EXPECTED_EVALUATION_COUNT == 1440


def test_current_completion_selects_ordered_component_winners(
    tmp_path: Path,
) -> None:
    completion_path = _write_completion(tmp_path)
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    assert len(completion["winners"]) == 18

    evidence = contract.load_hpo_completion_evidence(completion_path)
    assert evidence["hpo_profile"] == "screening"
    assert evidence["rows_per_arm"] == 18
    assert evidence["fold_count"] == 5
    assert len(evidence["arms"]) == 18
    assert len(evidence["winners"]) == 18
    assert evidence["evidence_binding"] == {
        "kind": contract.HPO_CAMPAIGN_EVIDENCE_KIND,
        "completion_path": str(completion_path.resolve()),
        "completion_file_sha256": _sha256_file(completion_path),
    }
    assert [winner["arm_name"] for winner in evidence["winners"]] == [
        winner["arm_name"] for winner in completion["winners"]
    ]
    contract.select_arm_winner(evidence, arm=evidence["arms"][0])


def test_completion_rejects_noneligible_full_catalog_winner_set(
    tmp_path: Path,
) -> None:
    completion_path = _write_completion(
        tmp_path,
        historical_carriers=True,
        include_noneligible_winners=True,
    )
    with pytest.raises(
        contract.LogPostHPOContractError,
        match="exact promotion-eligible winners",
    ):
        contract.load_hpo_completion_evidence(completion_path)


def test_completion_rejects_noneligible_fourteen_winner_set(
    tmp_path: Path,
) -> None:
    completion_path = _write_completion(
        tmp_path,
        include_noneligible_winners=True,
    )
    _rewrite_completion_winner_set(
        completion_path,
        arm_indices=(*range(10), 12, 13, 14, 10),
    )

    with pytest.raises(
        contract.LogPostHPOContractError,
        match="exact promotion-eligible winners",
    ):
        contract.load_hpo_completion_evidence(completion_path)


def test_historical_finalized_arm_uses_embedded_carriers(
    tmp_path: Path,
) -> None:
    completion_path = _write_completion(
        tmp_path,
        historical_carriers=True,
    )
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    evidence = contract.load_hpo_finalized_arm_evidence(
        summary_paths=[completion["winners"][0]["summary_path"]],
        hpo_profile="screening",
    )
    assert evidence["manifest_binding"]["manifest_sha256"] == "a" * 64
    assert evidence["freeze_binding"]["sha256"] == "b" * 64
    assert evidence["arms"][0]["name"] == completion["winners"][0]["arm_name"]


@pytest.mark.parametrize(
    ("identity", "match"),
    (
        ("source", "embedded scientific provenance"),
        ("profile", "embedded scientific provenance"),
        ("operator", "embedded scientific provenance"),
        ("runtime", "runtime data differs"),
    ),
)
def test_finalized_arm_rejects_embedded_identity_mismatch(
    tmp_path: Path,
    identity: str,
    match: str,
) -> None:
    completion_path = _write_completion(
        tmp_path,
        historical_carriers=True,
    )
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    summary_path = Path(completion["winners"][0]["summary_path"])
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    best = summary["best_config"]
    protocol = best["protocol"]
    log_study = protocol["log_study"]
    if identity == "source":
        changed_source = _source_checkout("e", "f")
        best["source_checkout"] = changed_source
        protocol["source_checkout"] = changed_source
    elif identity == "profile":
        changed_profile = copy.deepcopy(
            log_study["manifest"]["hpo_profile"]
        )
        changed_profile["profile_sha256"] = "e" * 64
        log_study["manifest"]["hpo_profile"] = changed_profile
        log_study["arm"]["hpo_profile"] = changed_profile
    elif identity == "operator":
        log_study["operator_contract"]["implementation"] = "changed"
    else:
        changed_runtime = {"fixture": "changed-runtime-data"}
        best["feature_bank_identity"] = changed_runtime
        protocol["feature_bank_identity"] = changed_runtime
    protocol["log_study_sha256"] = contract.stable_json_sha256(log_study)
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(contract.LogPostHPOContractError, match=match):
        contract.load_hpo_finalized_arm_evidence(
            summary_paths=[summary_path],
            hpo_profile="screening",
        )


def test_finalized_arms_reject_mixed_freeze_bindings(tmp_path: Path) -> None:
    summaries = _finalized_arm_inputs(
        tmp_path,
        arm_indices=(0, 1),
    )
    summary = json.loads(summaries[1].read_text(encoding="utf-8"))
    log_study = summary["best_config"]["protocol"]["log_study"]
    log_study["freeze"]["sha256"] = "e" * 64
    summary["best_config"]["protocol"]["log_study_sha256"] = (
        contract.stable_json_sha256(log_study)
    )
    summaries[1].write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(
        contract.LogPostHPOContractError,
        match="mixes source, manifest, or freeze identities",
    ):
        contract.load_hpo_finalized_arm_evidence(
            summary_paths=summaries,
            hpo_profile="screening",
        )


def test_completion_matches_real_profile_configs_without_adapter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        contract,
        "enumerate_line_graph_log_hpo_configs",
        _REAL_ENUMERATE_LOG_HPO_CONFIGS,
    )

    evidence = contract.load_hpo_completion_evidence(
        _write_completion(tmp_path)
    )
    selected = [
        contract.select_arm_winner(evidence, arm=arm)
        for arm in evidence["arms"]
    ]

    assert len(selected) == 18
    assert all(
        winner["selected_row"]["config"]
        == _REAL_ENUMERATE_LOG_HPO_CONFIGS(str(arm["name"]))[
            int(winner["selected_config_idx"])
        ]
        for winner, arm in zip(selected, evidence["arms"], strict=True)
    )


def test_completion_accepts_terminal_failed_configs_but_not_incomplete_configs(
    tmp_path: Path,
) -> None:
    completion_path = _write_completion(
        tmp_path,
        failed_configs_per_arm=1,
    )
    evidence = contract.load_hpo_completion_evidence(completion_path)
    selected = contract.select_arm_winner(
        evidence,
        arm=evidence["arms"][0],
    )
    assert selected["successful_config_count"] == 17
    assert selected["failed_config_count"] == 1
    assert selected["selected_config_idx"] not in {
        item["config_idx"] for item in selected["failed_configs"]
    }

    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    summary_path = Path(completion["winners"][0]["summary_path"])
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["incomplete_config_count"] = 1
    summary["n_missing_configs"] = 1
    summary["incomplete_config_indices"] = [
        summary["observed_config_indices"].pop()
    ]
    summary["missing_config_indices"] = list(
        summary["incomplete_config_indices"]
    )
    summary["campaign_is_complete"] = False
    summary["all_configs_terminal"] = False
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    completion["winners"][0]["summary_file_sha256"] = _sha256_file(
        summary_path
    )
    completion_path.write_text(json.dumps(completion), encoding="utf-8")
    evidence = contract.load_hpo_completion_evidence(completion_path)
    with pytest.raises(contract.LogPostHPOContractError, match="incomplete"):
        contract.select_arm_winner(evidence, arm=evidence["arms"][0])


def test_completion_rejects_winner_that_differs_from_its_summary(
    tmp_path: Path,
) -> None:
    completion_path = _write_completion(tmp_path)
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    completion["winners"][0]["selected_common_step"] += 1
    completion_path.write_text(json.dumps(completion), encoding="utf-8")
    evidence = contract.load_hpo_completion_evidence(completion_path)
    with pytest.raises(
        contract.LogPostHPOContractError,
        match="differs from its summary",
    ):
        contract.select_arm_winner(evidence, arm=evidence["arms"][0])


def test_completion_rejects_noncanonical_grid_search_profile(
    tmp_path: Path,
) -> None:
    completion_path = _write_completion(tmp_path)
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    summary_path = Path(completion["winners"][0]["summary_path"])
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["search_profile"] = "screening"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    completion["winners"][0]["summary_file_sha256"] = _sha256_file(
        summary_path
    )
    completion_path.write_text(json.dumps(completion), encoding="utf-8")
    evidence = contract.load_hpo_completion_evidence(completion_path)
    with pytest.raises(contract.LogPostHPOContractError, match="incomplete"):
        contract.select_arm_winner(evidence, arm=evidence["arms"][0])


def test_completion_rejects_profile_binding_or_artifact_drift(
    tmp_path: Path,
) -> None:
    completion_path = _write_completion(tmp_path)
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    completion["science"]["manifest"]["hpo_profile"][
        "fold_membership_sha256"
    ] = "0" * 64
    completion_path.write_text(json.dumps(completion), encoding="utf-8")
    with pytest.raises(
        contract.LogPostHPOContractError,
        match="incomplete",
    ):
        contract.load_hpo_completion_evidence(completion_path)

    completion_path = _write_completion(tmp_path)
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    summary_path = Path(completion["winners"][0]["summary_path"])
    summary_path.write_text("{}\n", encoding="utf-8")
    with pytest.raises(
        contract.LogPostHPOContractError,
        match="changed after completion",
    ):
        contract.load_hpo_completion_evidence(completion_path)


def test_completion_rejects_malformed_producer_source(
    tmp_path: Path,
) -> None:
    completion_path = _write_completion(tmp_path)
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    completion["science"]["source_checkout"]["git"]["commit"] = "a" * 39
    completion_path.write_text(json.dumps(completion), encoding="utf-8")
    with pytest.raises(
        contract.LogPostHPOContractError,
        match="clean committed source tree",
    ):
        contract.load_hpo_completion_evidence(completion_path)


def test_current_completion_builds_exact_18_by_5_by_16_plan(
    tmp_path: Path,
) -> None:
    completion_path = _write_completion(tmp_path)
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    assert len(completion["winners"]) == 18
    python_executable = str(
        (tmp_path / "env" / "bin" / "python").resolve()
    )

    plan = contract.build_plan(
        hpo_completion_path=completion_path,
        output_root=tmp_path / "post-hpo",
        python_executable=python_executable,
        model_cache_root=tmp_path / "models",
        runtime_feature_batch_size=4,
    )
    assert len(plan["science_identity"]["winners"]) == 18
    assert plan["science_identity"]["post_hpo_seeds"] == [0, 1, 2, 3, 4]
    assert plan["science_identity"]["evaluation_inventory"] == {
        "name": "paper_16",
        "case_ids": list(contract.PAPER_16_CASE_IDS),
    }
    assert len(plan["rows"]) == 90
    assert plan["rows"][0]["task_index"] == 0
    assert plan["rows"][-1]["task_index"] == 89
    assert [row["arm_index"] for row in plan["rows"][::5]] == list(range(18))
    assert len(plan["rows"]) * len(contract.PAPER_16_CASE_IDS) == 1440
    assert Path(plan["plan_path"]).name == contract.PLAN_FILENAME
    assert plan["rows"][0]["arm_sha256"] == plan["science_identity"][
        "winners"
    ][0]["arm_sha256"]
    assert plan["rows"][0]["train_argv"][0] == python_executable
    assert plan["hpo_evidence"] == {
        "kind": contract.HPO_CAMPAIGN_EVIDENCE_KIND,
        "completion_path": str(completion_path.resolve()),
        "completion_file_sha256": _sha256_file(completion_path),
    }
    assert plan["science_identity"]["consumer_source_checkout"] == (
        _source_checkout("c", "d")
    )
    assert plan["science_identity"]["manifest"]["hpo_profile"]["name"] == (
        "screening"
    )


def test_finalized_arms_plan_is_dense_but_keeps_canonical_task_identity(
    tmp_path: Path,
) -> None:
    summaries = _finalized_arm_inputs(
        tmp_path,
        arm_indices=(0, 7),
    )
    plan = contract.build_plan(
        hpo_summary_paths=summaries,
        hpo_profile="screening",
        output_root=tmp_path / "post-hpo",
        python_executable=str(
            (tmp_path / "env" / "bin" / "python").resolve()
        ),
        model_cache_root=tmp_path / "models",
    )

    assert len(plan["science_identity"]["winners"]) == 2
    assert len(plan["rows"]) == 10
    assert [row["array_index"] for row in plan["rows"]] == list(range(10))
    assert [row["task_index"] for row in plan["rows"]] == [
        0,
        1,
        2,
        3,
        4,
        35,
        36,
        37,
        38,
        39,
    ]
    assert contract.plan_array_row(plan, 5)["task_index"] == 35
    assert contract.plan_row(plan, 35)["array_index"] == 5
    assert Path(plan["plan_path"]).name == "post_hpo_plan_arms_00-07.json"


def test_direct_selections_build_dense_reusable_component_plan(
    tmp_path: Path,
) -> None:
    packet_path, selections = _write_direct_selection_evidence(
        tmp_path,
        arm_indices=(0, 7),
    )
    plan = contract.build_plan(
        hpo_packet_path=packet_path,
        hpo_selections=selections,
        hpo_profile="screening",
        output_root=tmp_path / "post-hpo",
        python_executable=str((tmp_path / "env" / "bin" / "python").resolve()),
        model_cache_root=tmp_path / "models",
    )

    assert plan["hpo_evidence"]["kind"] == (
        contract.HPO_DIRECT_SELECTION_EVIDENCE_KIND
    )
    assert len(plan["science_identity"]["winners"]) == 2
    assert len(plan["rows"]) == 10
    assert [row["task_index"] for row in plan["rows"]] == [
        0,
        1,
        2,
        3,
        4,
        35,
        36,
        37,
        38,
        39,
    ]
    row = plan["rows"][0]
    assert "--hpo-summary" not in row["train_argv"]
    assert row["hpo_selection_evidence"] == plan["science_identity"][
        "winners"
    ][0]["selection_evidence"]
    assert all(
        key not in row
        for key in (
            "hpo_summary_path",
            "hpo_summary_file_sha256",
            "hpo_best_config_path",
            "hpo_best_config_file_sha256",
        )
    )
    metadata = contract.promotion_metadata(plan, row)
    assert metadata["hpo_packet_evidence"] == {
        key: plan["hpo_evidence"][key]
        for key in (
            "kind",
            "packet_path",
            "packet_file_sha256",
            "packet_sha256",
            "hpo_profile",
        )
    }
    assert metadata["hpo_selection_evidence"] == row[
        "hpo_selection_evidence"
    ]
    assert contract.validate_plan(plan) == plan


def test_quadratic_finalized_arm_plan_round_trips(
    tmp_path: Path,
) -> None:
    summaries = _finalized_arm_inputs(tmp_path, arm_indices=(12,))
    plan = contract.build_plan(
        hpo_summary_paths=summaries,
        hpo_profile="screening",
        output_root=tmp_path / "post-hpo",
        python_executable=str((tmp_path / "env" / "bin" / "python").resolve()),
        model_cache_root=tmp_path / "models",
    )

    assert [row["task_index"] for row in plan["rows"]] == [
        60,
        61,
        62,
        63,
        64,
    ]
    assert all(row["operator"] == "quadratic" for row in plan["rows"])
    assert all(
        row["selected_hpo_row"]["config"][
            "dagformer_attention_backend"
        ]
        == "quadratic"
        for row in plan["rows"]
    )
    assert all(
        "--neuron-message-implementation" not in row["train_argv"]
        for row in plan["rows"]
    )
    assert contract.validate_plan(plan) == plan

    plan_path = Path(plan["plan_path"])
    plan_path.parent.mkdir(parents=True)
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    assert contract.load_plan(plan_path) == plan


def test_component_gcn_finalized_arm_plan_round_trips(
    tmp_path: Path,
) -> None:
    summaries = _finalized_arm_inputs(
        tmp_path,
        arm_indices=(14, 15, 16, 17),
    )
    plan = contract.build_plan(
        hpo_summary_paths=summaries,
        hpo_profile="screening",
        output_root=tmp_path / "post-hpo",
        python_executable=str((tmp_path / "env" / "bin" / "python").resolve()),
        model_cache_root=tmp_path / "models",
    )

    assert [row["task_index"] for row in plan["rows"]] == list(range(70, 90))
    assert all(row["operator"] == "dirgnn_gcn" for row in plan["rows"])
    assert all(row["selected_config_idx"] == 12 for row in plan["rows"])
    assert all(
        row["selected_hpo_row"]["search_profile"] == "screening"
        and row["selected_hpo_row"]["config"]["dirgnn_convolution"] == "gcn"
        for row in plan["rows"]
    )
    assert all(
        row["train_argv"].count("--dirgnn-convolution") == 1
        and row["train_argv"][
            row["train_argv"].index("--dirgnn-convolution") + 1
        ]
        == "gcn"
        for row in plan["rows"]
    )
    assert all(
        winner["successful_config_count"] == 6
        for winner in plan["science_identity"]["winners"]
    )
    assert contract.validate_plan(plan) == plan

    plan_path = Path(plan["plan_path"])
    plan_path.parent.mkdir(parents=True)
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    assert contract.load_plan(plan_path) == plan


def test_component_gcn_finalized_arm_rejects_noncampaign_indices(
    tmp_path: Path,
) -> None:
    summary_path = _finalized_arm_inputs(
        tmp_path,
        arm_indices=(16,),
    )[0]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["attempted_config_indices"].append(95)
    summary["n_expected_configs"] += 1
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(
        contract.LogPostHPOContractError,
        match="incomplete for screening",
    ):
        contract.build_plan(
            hpo_summary_paths=[summary_path],
            hpo_profile="screening",
            output_root=tmp_path / "post-hpo",
            python_executable=str(
                (tmp_path / "env" / "bin" / "python").resolve()
            ),
            model_cache_root=tmp_path / "models",
        )


def test_component_gcn_direct_selection_is_not_admitted(
    tmp_path: Path,
) -> None:
    packet_path, selections = _write_direct_selection_evidence(
        tmp_path,
        arm_indices=(16,),
    )

    with pytest.raises(
        contract.LogPostHPOContractError,
        match="require finalized HPO summaries",
    ):
        contract.build_plan(
            hpo_packet_path=packet_path,
            hpo_selections=selections,
            hpo_profile="screening",
            output_root=tmp_path / "post-hpo",
            python_executable=str(
                (tmp_path / "env" / "bin" / "python").resolve()
            ),
            model_cache_root=tmp_path / "models",
        )


def test_quadratic_direct_selection_uses_the_primary_arm_local_path(
    tmp_path: Path,
) -> None:
    packet_path, selections = _write_direct_selection_evidence(
        tmp_path,
        arm_indices=(12,),
    )
    plan = contract.build_plan(
        hpo_packet_path=packet_path,
        hpo_selections=selections,
        hpo_profile="screening",
        output_root=tmp_path / "post-hpo",
        python_executable=str((tmp_path / "env" / "bin" / "python").resolve()),
        model_cache_root=tmp_path / "models",
    )

    assert plan["mode"] == contract.PLAN_MODE
    assert [row["task_index"] for row in plan["rows"]] == [
        60,
        61,
        62,
        63,
        64,
    ]
    assert plan["rows"][0]["operator"] == "quadratic"
    assert plan["rows"][0]["selected_hpo_row"]["config"][
        "dagformer_attention_backend"
    ] == "quadratic"
    assert contract.validate_plan(plan) == plan


def test_direct_selection_delegates_each_fold_to_producer_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    packet_path, selections = _write_direct_selection_evidence(tmp_path)
    calls: list[dict[str, object]] = []

    def validate_fold_result(
        payload: object,
        *,
        backend: str,
        config_idx: int,
        seed: int,
        fold_index: int,
        protocol: object,
        config: object,
    ) -> bool:
        assert isinstance(payload, dict)
        assert protocol == payload["protocol"]
        assert config == payload["config"]
        calls.append(
            {
                "backend": backend,
                "config_idx": config_idx,
                "seed": seed,
                "fold_index": fold_index,
            }
        )
        return True

    monkeypatch.setattr(
        contract,
        "line_graph_hpo_fold_result_matches_contract",
        validate_fold_result,
    )
    evidence = contract.load_hpo_direct_selection_evidence(
        packet_path=packet_path,
        selections=selections,
        hpo_profile="screening",
    )

    assert [call["fold_index"] for call in calls] == list(range(5))
    assert all(call["seed"] == 0 for call in calls)
    assert all(
        call["backend"] == evidence["winners"][0]["backend"]
        and call["config_idx"] == evidence["winners"][0]["config_idx"]
        for call in calls
    )


def test_direct_selection_rejects_fold_outside_producer_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    packet_path, selections = _write_direct_selection_evidence(tmp_path)
    monkeypatch.setattr(
        contract,
        "line_graph_hpo_fold_result_matches_contract",
        lambda *_args, **_kwargs: False,
    )

    with pytest.raises(
        contract.LogPostHPOContractError,
        match="canonical producer fold-result contract",
    ):
        contract.load_hpo_direct_selection_evidence(
            packet_path=packet_path,
            selections=selections,
            hpo_profile="screening",
        )


def test_direct_selection_validates_but_does_not_copy_fold_projections(
    tmp_path: Path,
) -> None:
    packet_path, selections = _write_direct_selection_evidence(tmp_path)
    packet = json.loads(packet_path.read_text(encoding="utf-8"))
    run_root = Path(packet["execution"]["run_root"])
    arm_name = selections[0].split("=", 1)[0]
    config_idx = int(selections[0].split("=", 1)[1].split(":", 1)[0])
    producer_projections: list[str] = []
    for fold_index in range(5):
        producer_projection = f"{fold_index + 1:x}" * 64
        producer_projections.append(producer_projection)
        fold_path = (
            run_root
            / "hpo"
            / arm_name
            / "line_graph_hpo"
            / "dagformer"
            / "fold_results"
            / f"config_{config_idx:03d}_seed0_fold{fold_index:02d}.json"
        )
        fold = json.loads(fold_path.read_text(encoding="utf-8"))
        fold["config"]["log_study_projection_manifest_sha256"] = (
            producer_projection
        )
        log_study = fold["protocol"]["log_study"]
        log_study["projection_manifest_sha256"] = producer_projection
        fold["protocol"]["log_study_sha256"] = contract.stable_json_sha256(
            log_study
        )
        metrics_path = Path(fold["metrics_path"])
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        metrics["trainer_config"]["protocol"] = fold["protocol"]
        metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
        fold_path.write_text(json.dumps(fold), encoding="utf-8")

    evidence = contract.load_hpo_direct_selection_evidence(
        packet_path=packet_path,
        selections=selections,
        hpo_profile="screening",
    )
    winner = evidence["winners"][0]
    assert "log_study_projection_manifest_sha256" not in winner["config"]
    assert (
        "projection_manifest_sha256"
        not in winner["selected_row"]["protocol"]["log_study"]
    )
    assert all(
        "projection_manifest_sha256" not in fold
        for fold in winner["selection_evidence"]["fold_results"]
    )
    assert [
        json.loads(
            Path(fold["result_path"]).read_text(encoding="utf-8")
        )["config"]["log_study_projection_manifest_sha256"]
        for fold in winner["selection_evidence"]["fold_results"]
    ] == producer_projections
    serialized_evidence = json.dumps(evidence, sort_keys=True)
    assert all(
        producer_projection not in serialized_evidence
        for producer_projection in producer_projections
    )

    first_fold_path = Path(
        winner["selection_evidence"]["fold_results"][0]["result_path"]
    )
    mismatched_fold = json.loads(
        first_fold_path.read_text(encoding="utf-8")
    )
    mismatched_fold["config"][
        "log_study_projection_manifest_sha256"
    ] = "f" * 64
    first_fold_path.write_text(json.dumps(mismatched_fold), encoding="utf-8")
    with pytest.raises(
        contract.LogPostHPOContractError,
        match="DAGformer operator provenance",
    ):
        contract.load_hpo_direct_selection_evidence(
            packet_path=packet_path,
            selections=selections,
            hpo_profile="screening",
        )


def test_direct_plan_round_trip_ignores_process_local_projection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    packet_path, selections = _write_direct_selection_evidence(tmp_path)
    plan = contract.build_plan(
        hpo_packet_path=packet_path,
        hpo_selections=selections,
        hpo_profile="screening",
        output_root=tmp_path / "post-hpo",
        python_executable=str((tmp_path / "env" / "bin" / "python").resolve()),
        model_cache_root=tmp_path / "models",
    )
    plan_path = Path(plan["plan_path"])
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    original_enumerate = contract.enumerate_line_graph_log_hpo_configs

    def enumerate_with_new_projection(
        arm_name: str,
    ) -> list[dict[str, object]]:
        configs = [dict(config) for config in original_enumerate(arm_name)]
        for config in configs:
            if "log_study_projection_manifest_sha256" in config:
                config["log_study_projection_manifest_sha256"] = "e" * 64
        return configs

    monkeypatch.setattr(
        contract,
        "enumerate_line_graph_log_hpo_configs",
        enumerate_with_new_projection,
    )

    assert contract.load_plan(plan_path) == plan


def test_direct_selection_rejects_missing_or_changed_fold_evidence(
    tmp_path: Path,
) -> None:
    packet_path, selections = _write_direct_selection_evidence(tmp_path)
    plan = contract.build_plan(
        hpo_packet_path=packet_path,
        hpo_selections=selections,
        hpo_profile="screening",
        output_root=tmp_path / "post-hpo",
        python_executable=str((tmp_path / "env" / "bin" / "python").resolve()),
        model_cache_root=tmp_path / "models",
    )
    metrics_path = Path(
        plan["hpo_evidence"]["selections"][0]["fold_results"][0][
            "metrics_path"
        ]
    )
    metrics_path.write_text(
        metrics_path.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )
    with pytest.raises(contract.LogPostHPOContractError):
        contract.validate_plan(plan)

    packet_path, selections = _write_direct_selection_evidence(
        tmp_path / "missing"
    )
    evidence = contract.load_hpo_direct_selection_evidence(
        packet_path=packet_path,
        selections=selections,
        hpo_profile="screening",
    )
    missing_path = Path(
        evidence["evidence_binding"]["selections"][0]["fold_results"][4][
            "result_path"
        ]
    )
    missing_path.unlink()
    with pytest.raises((FileNotFoundError, contract.LogPostHPOContractError)):
        contract.load_hpo_direct_selection_evidence(
            packet_path=packet_path,
            selections=selections,
            hpo_profile="screening",
        )


def test_direct_selection_rejects_changed_packet_runtime_identity(
    tmp_path: Path,
) -> None:
    packet_path, selections = _write_direct_selection_evidence(tmp_path)
    packet = json.loads(packet_path.read_text(encoding="utf-8"))
    packet["science"]["data_contract"]["runtime_data"]["runtime_pool_sizes"][
        "train_support_size"
    ] = 999
    packet["packet_sha256"] = contract.stable_json_sha256(
        {
            key: value
            for key, value in packet.items()
            if key != "packet_sha256"
        }
    )
    packet_path.write_text(json.dumps(packet), encoding="utf-8")

    with pytest.raises(
        contract.LogPostHPOContractError,
        match="runtime data differs",
    ):
        contract.load_hpo_direct_selection_evidence(
            packet_path=packet_path,
            selections=selections,
            hpo_profile="screening",
        )


def test_direct_selection_rejects_noncomponent_or_out_of_profile_arm(
    tmp_path: Path,
) -> None:
    packet_path, selections = _write_direct_selection_evidence(tmp_path)
    with pytest.raises(
        contract.LogPostHPOContractError,
        match="not promotion eligible",
    ):
        contract.load_hpo_direct_selection_evidence(
            packet_path=packet_path,
            selections=["dirgnn_raw_neuron_graph=2:100"],
            hpo_profile="screening",
        )
    arm_name = selections[0].split("=", 1)[0]
    with pytest.raises(
        contract.LogPostHPOContractError,
        match="outside the screening profile",
    ):
        contract.load_hpo_direct_selection_evidence(
            packet_path=packet_path,
            selections=[f"{arm_name}=1:100"],
            hpo_profile="screening",
        )


def test_post_hpo_rejects_finalized_noneligible_arm_summary(tmp_path: Path) -> None:
    summaries = _finalized_arm_inputs(
        tmp_path,
        arm_indices=(18,),
    )
    with pytest.raises(
        contract.LogPostHPOContractError,
        match="promotion-eligible component",
    ):
        contract.build_plan(
            hpo_summary_paths=summaries,
            hpo_profile="screening",
            output_root=tmp_path / "post-hpo",
            python_executable=str(
                (tmp_path / "env" / "bin" / "python").resolve()
            ),
            model_cache_root=tmp_path / "models",
        )


def test_per_arm_artifacts_reuse_the_same_paths_and_checkpoint_metadata(
    tmp_path: Path,
) -> None:
    completion_path = _write_completion(
        tmp_path,
        historical_carriers=True,
    )
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    partial = contract.build_plan(
        hpo_summary_paths=[
            Path(completion["winners"][0]["summary_path"]),
        ],
        hpo_profile="screening",
        output_root=tmp_path / "post-hpo",
        python_executable=str((tmp_path / "env" / "bin" / "python").resolve()),
        model_cache_root=tmp_path / "models",
    )
    expanded = contract.build_plan(
        hpo_summary_paths=[
            Path(completion["winners"][0]["summary_path"]),
            Path(completion["winners"][1]["summary_path"]),
        ],
        hpo_profile="screening",
        output_root=tmp_path / "post-hpo",
        python_executable=str((tmp_path / "env" / "bin" / "python").resolve()),
        model_cache_root=tmp_path / "models",
    )

    artifact_fields = (
        "train_output_dir",
        "promotion_summary_path",
        "evaluation_output_dir",
        "raw_graph_output_dir",
        "evaluation_summary_path",
    )
    assert {
        field: partial["rows"][0][field] for field in artifact_fields
    } == {
        field: expanded["rows"][0][field] for field in artifact_fields
    }
    assert contract.promotion_metadata(
        partial,
        partial["rows"][0],
    ) == contract.promotion_metadata(expanded, expanded["rows"][0])


def test_direct_per_arm_metadata_is_stable_when_later_arms_are_added(
    tmp_path: Path,
) -> None:
    packet_path, selections = _write_direct_selection_evidence(
        tmp_path,
        arm_indices=(0, 1),
    )
    common = {
        "hpo_packet_path": packet_path,
        "hpo_profile": "screening",
        "output_root": tmp_path / "post-hpo",
        "python_executable": str(
            (tmp_path / "env" / "bin" / "python").resolve()
        ),
        "model_cache_root": tmp_path / "models",
    }
    partial = contract.build_plan(
        hpo_selections=selections[:1],
        **common,
    )
    expanded = contract.build_plan(
        hpo_selections=selections,
        **common,
    )

    assert contract.promotion_metadata(
        partial,
        partial["rows"][0],
    ) == contract.promotion_metadata(expanded, expanded["rows"][0])


def test_finalized_arm_evidence_rejects_summary_tampering(
    tmp_path: Path,
) -> None:
    summaries = _finalized_arm_inputs(
        tmp_path,
        arm_indices=(0,),
    )
    plan = contract.build_plan(
        hpo_summary_paths=summaries,
        hpo_profile="screening",
        output_root=tmp_path / "post-hpo",
        python_executable=str((tmp_path / "env" / "bin" / "python").resolve()),
        model_cache_root=tmp_path / "models",
    )
    summaries[0].write_text(
        summaries[0].read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )
    with pytest.raises(contract.LogPostHPOContractError):
        contract.validate_plan(plan)


def test_plan_validation_rejects_boolean_integer_identity(tmp_path: Path) -> None:
    plan = contract.build_plan(
        hpo_completion_path=_write_completion(tmp_path),
        output_root=tmp_path / "post-hpo",
        python_executable=str((tmp_path / "env" / "bin" / "python").resolve()),
        model_cache_root=tmp_path / "models",
    )
    tampered = copy.deepcopy(plan)
    tampered["rows"][0]["seed"] = False
    with pytest.raises(
        contract.LogPostHPOContractError,
        match="seed must be an integer",
    ):
        contract.validate_plan(tampered)


def test_plan_reloads_completion_bytes_and_separates_evaluator_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_path = _write_completion(tmp_path)
    plan = contract.build_plan(
        hpo_completion_path=completion_path,
        output_root=tmp_path / "post-hpo",
        python_executable=str((tmp_path / "env" / "bin" / "python").resolve()),
        model_cache_root=tmp_path / "models",
    )
    completion_path.write_text(
        completion_path.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )
    with pytest.raises(
        contract.LogPostHPOContractError,
        match="completion changed",
    ):
        contract.validate_plan(plan)

    completion_path = _write_completion(tmp_path)
    plan = contract.build_plan(
        hpo_completion_path=completion_path,
        output_root=tmp_path / "post-hpo-2",
        python_executable=str((tmp_path / "env" / "bin" / "python").resolve()),
        model_cache_root=tmp_path / "models",
    )
    monkeypatch.setattr(
        contract,
        "_current_consumer_source_checkout",
        lambda: _source_checkout("e", "f"),
    )
    plan_path = Path(plan["plan_path"])
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(
        contract.LogPostHPOContractError,
        match="checkpoint producer source changed",
    ):
        contract.load_plan(plan_path)
    assert contract.load_evaluation_plan(plan_path) == plan


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("train_argv", ["/bin/false"]),
        ("train_output_dir", "/outside/train"),
        ("evaluation_summary_path", "/outside/summary.json"),
        ("hpo_summary_file_sha256", "0" * 64),
    ),
)
def test_plan_validation_rejects_command_path_or_digest_drift(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    plan = contract.build_plan(
        hpo_completion_path=_write_completion(tmp_path),
        output_root=tmp_path / "post-hpo",
        python_executable=str((tmp_path / "env" / "bin" / "python").resolve()),
        model_cache_root=tmp_path / "models",
    )
    tampered = copy.deepcopy(plan)
    tampered["rows"][0][field] = value
    with pytest.raises(contract.LogPostHPOContractError):
        contract.validate_plan(tampered)


def test_training_binding_accepts_exact_row_and_rejects_drift(
    tmp_path: Path,
) -> None:
    plan = contract.build_plan(
        hpo_completion_path=_write_completion(tmp_path),
        output_root=tmp_path / "post-hpo",
        python_executable=str((tmp_path / "env" / "bin" / "python").resolve()),
        model_cache_root=tmp_path / "models",
    )
    row = plan["rows"][0]
    kwargs = {
        "backend": row["backend"],
        "seed": row["seed"],
        "hpo_selection": row["selected_hpo_row"],
        "hpo_summary_path": row["hpo_summary_path"],
        "output_dir": row["train_output_dir"],
        "feature_source": "runtime",
        "feature_bank_root": "",
        "runtime_feature_device": "cuda:0",
        "runtime_feature_batch_size": 8,
        "device": "cuda:0",
        "hpo_selection_source": "parent_checkout",
        "checkpoint_policy": "best",
        "source_checkout": plan["science_identity"][
            "consumer_source_checkout"
        ],
    }
    metadata = contract.require_training_binding(plan, row, **kwargs)
    assert metadata["task_index"] == row["task_index"]
    assert metadata["arm_sha256"] == row["arm_sha256"]
    assert metadata["arm_name"] == row["arm_name"]
    assert metadata["selected_config"] == row["selected_hpo_row"]["config"]
    assert "hpo_completion_file_sha256" not in metadata
    with pytest.raises(contract.LogPostHPOContractError, match="arguments differ"):
        contract.require_training_binding(plan, row, **{**kwargs, "seed": 99})


def test_direct_training_binding_requires_plan_selection_without_summary(
    tmp_path: Path,
) -> None:
    packet_path, selections = _write_direct_selection_evidence(tmp_path)
    plan = contract.build_plan(
        hpo_packet_path=packet_path,
        hpo_selections=selections,
        hpo_profile="screening",
        output_root=tmp_path / "post-hpo",
        python_executable=str((tmp_path / "env" / "bin" / "python").resolve()),
        model_cache_root=tmp_path / "models",
    )
    row = plan["rows"][0]
    kwargs = {
        "backend": row["backend"],
        "seed": row["seed"],
        "hpo_selection": row["selected_hpo_row"],
        "hpo_summary_path": "",
        "output_dir": row["train_output_dir"],
        "feature_source": "runtime",
        "feature_bank_root": "",
        "runtime_feature_device": "cuda:0",
        "runtime_feature_batch_size": 8,
        "device": "cuda:0",
        "hpo_selection_source": "parent_checkout",
        "checkpoint_policy": "best",
        "source_checkout": plan["science_identity"][
            "consumer_source_checkout"
        ],
    }
    metadata = contract.require_training_binding(plan, row, **kwargs)
    assert metadata["hpo_selection_evidence"] == row[
        "hpo_selection_evidence"
    ]
    with pytest.raises(contract.LogPostHPOContractError, match="arguments differ"):
        contract.require_training_binding(
            plan,
            row,
            **{**kwargs, "hpo_summary_path": "summary.json"},
        )


def test_evaluation_runtime_identity_is_exact_paper_16(tmp_path: Path) -> None:
    plan = contract.build_plan(
        hpo_completion_path=_write_completion(tmp_path),
        output_root=tmp_path / "post-hpo",
        python_executable=str((tmp_path / "env" / "bin" / "python").resolve()),
        model_cache_root=tmp_path / "models",
    )
    identity = {
        "benchmark": "interpbench",
        "feature_source": "runtime_interpbench",
        "case_ids": list(contract.PAPER_16_CASE_IDS),
        "support_example_count": 100,
    }
    assert contract.require_evaluation_runtime_data_identity(plan, identity) == identity
    with pytest.raises(contract.LogPostHPOContractError, match="sampled paper_16"):
        contract.require_evaluation_runtime_data_identity(
            plan,
            {**identity, "case_ids": [*identity["case_ids"], "39"]},
        )


def test_json_loader_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text('{"status": "passed", "status": "failed"}', encoding="utf-8")
    with pytest.raises(contract.LogPostHPOContractError, match="Duplicate JSON key"):
        contract.load_json_mapping(path, surface="test")
