from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from mi.evaluation.interpbench_runtime_contract import (
    OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS,
)
from scripts.line_graph import aggregate_log_post_hpo as aggregation
from scripts.line_graph.log_post_hpo_contract import canonical_paper_16_case_ids


_EVALUATOR_SOURCE_IDENTITY = {
    "repository_sha": "a" * 40,
    "source_tree_sha256": "b" * 64,
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_row_summary(
    tmp_path: Path,
    *,
    case_auroc: float = 0.5,
    summary_auroc: float = 0.5,
) -> tuple[dict[str, object], dict[str, object]]:
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    output_dir = tmp_path / "official"
    raw_dir = tmp_path / "raw"
    output_dir.mkdir()
    raw_dir.mkdir()
    row: dict[str, object] = {
        "task_index": 0,
        "arm_index": 0,
        "arm_sha256": "a" * 64,
        "arm_name": "arm",
        "backend": "dagformer",
        "seed": 0,
        "selected_config_idx": 7,
        "selected_common_step": 250,
        "hpo_summary_file_sha256": "1" * 64,
        "hpo_best_config_file_sha256": "2" * 64,
        "selected_hpo_row": {
            "config": {
                "backend": "dagformer",
                "log_study_arm_name": "arm",
            }
        },
        "modular_selection": {"graph_learning": "dagformer"},
        "operator": "factorized_candidate_a",
        "train_output_dir": str(tmp_path),
        "promotion_summary_path": str(tmp_path / "promotion.json"),
        "evaluation_output_dir": str(output_dir),
        "raw_graph_output_dir": str(raw_dir),
        "evaluation_summary_path": str(tmp_path / "summary.json"),
    }
    cases: dict[str, dict[str, object]] = {}
    for case_id in canonical_paper_16_case_ids():
        output = output_dir / f"{case_id}.json"
        raw_graph = raw_dir / f"{case_id}.pt"
        output.write_text(
            json.dumps(
                {
                    "benchmark": "interpbench",
                    "case_id": case_id,
                    "curve": {
                        "auroc": case_auroc,
                        "average_precision": 0.25,
                    },
                }
            ),
            encoding="utf-8",
        )
        raw_graph.write_bytes(f"graph-{case_id}".encode())
        cases[case_id] = {
            "output_path": str(output),
            "raw_graph_path": str(raw_graph),
            "auroc": case_auroc,
            "average_precision": 0.25,
        }
    payload: dict[str, object] = {
        "schema_version": 1,
        "status": "complete",
        "task_index": 0,
        "arm_name": "arm",
        "backend": "dagformer",
        "seed": 0,
        "selected_config_idx": 7,
        "selected_common_step": 250,
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": _sha256_file(checkpoint),
        "evaluation_contract": "paper_16",
        "case_ids": list(canonical_paper_16_case_ids()),
        "macro_metrics": {
            "auroc": summary_auroc,
            "average_precision": 0.25,
        },
        "cases": cases,
    }
    Path(row["evaluation_summary_path"]).write_text(
        json.dumps(payload, sort_keys=True),
        encoding="utf-8",
    )
    return row, payload


def _plan_for_row(row: Mapping[str, object]) -> dict[str, object]:
    # The plan's producer and consumer checkouts are compared against the
    # promotion receipt, so both sides must carry the same complete provenance
    # shape production writes. The dependency block is derived from the pinned
    # gitlinks so it follows the pins rather than freezing a copy of them.
    source = {
        "git": {
            "available": True,
            "commit": "a" * 40,
            "dirty": False,
            "worktree_scope": "whole_superproject",
            "untracked_files": "all",
            "submodule_status_available": True,
        },
        "source_tree_digest": {
            "algorithm": "sha256",
            "sha256": "b" * 64,
        },
        "official_interpbench_dependency_worktrees": {
            path: {
                "gitlink": gitlink,
                "checkout_commit": gitlink,
                "dirty": False,
                "initialized": True,
            }
            for path, gitlink in OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS.items()
        },
    }
    direct_selection = "hpo_selection_evidence" in row
    plan = {
        "hpo_evidence": (
            {
                "kind": "direct_arm_selections",
                "packet_path": "/hpo/packet.json",
                "packet_file_sha256": "3" * 64,
                "packet_sha256": "4" * 64,
                "hpo_profile": "screening",
            }
            if direct_selection
            else {"kind": "finalized_arms"}
        ),
        "science_identity": {
            "hpo_profile": "screening",
            "manifest": {
                "hpo_profile": {
                    "name": "screening",
                    "rows_per_arm": 18,
                    "fold_count": 5,
                    "row_indices_sha256": "4" * 64,
                    "row_table_sha256": "5" * 64,
                    "fold_membership_sha256": "6" * 64,
                    "profile_sha256": "7" * 64,
                }
            },
            "freeze": {"sha256": "8" * 64},
            "data_contract": {"resolved_cv": {"identity_sha256": "9" * 64}},
            "producer_source_checkout": source,
            "consumer_source_checkout": source,
            "winners": [{"arm_name": row["arm_name"]}],
        },
        "execution_identity": {
            "feature_contract": {
                "feature_source": "runtime",
                "official_eval_example_count": 100,
            }
        },
    }
    checkpoint = Path(str(row["train_output_dir"])) / "checkpoint.pt"
    Path(str(row["promotion_summary_path"])).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "complete",
                "task_index": row["task_index"],
                "arm_name": row["arm_name"],
                "backend": row["backend"],
                "seed": row["seed"],
                "selected_config_idx": row["selected_config_idx"],
                "selected_common_step": row["selected_common_step"],
                "promotion_metadata": aggregation.promotion_metadata(
                    plan,
                    row,
                ),
                "checkpoint_path": str(checkpoint),
                "checkpoint_sha256": _sha256_file(checkpoint),
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return plan


def _feature_identities() -> dict[str, dict[str, object]]:
    return {
        case_id: {
            "case_ids": [case_id],
            "combined_sha256": hashlib.sha256(case_id.encode()).hexdigest(),
        }
        for case_id in canonical_paper_16_case_ids()
    }


def _install_official_loader_stub(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    plan: Mapping[str, object],
    row: Mapping[str, object],
    feature_identities: Mapping[str, Mapping[str, object]],
    raw_graph_sha256: str | None = None,
    prediction_update: Mapping[str, object] | None = None,
    evaluator_source_updates_by_case: (
        Mapping[str, Mapping[str, object]] | None
    ) = None,
) -> list[str]:
    calls: list[str] = []

    def expected_prediction(
        *,
        row: Mapping[str, object],
        checkpoint_sha256: str,
        feature_identity: Mapping[str, object],
        **_kwargs: object,
    ) -> dict[str, object]:
        return {
            "training_seed": row["seed"],
            "selected_config_idx": row["selected_config_idx"],
            "selected_common_step": row["selected_common_step"],
            "arm_sha256": row["arm_sha256"],
            "checkpoint_sha256": checkpoint_sha256,
            "feature_identity": dict(feature_identity),
        }

    monkeypatch.setattr(
        aggregation,
        "expected_line_graph_prediction_provenance",
        expected_prediction,
    )

    def load_artifact(path: Path) -> dict[str, object]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        case_id = str(payload["case_id"])
        calls.append(case_id)
        raw_graph = tmp_path / "raw" / f"{case_id}.pt"
        checkpoint = Path(tmp_path / "checkpoint.pt")
        prediction = aggregation.expected_line_graph_prediction_provenance(
            plan=plan,
            row=row,
            checkpoint_sha256=_sha256_file(checkpoint),
            feature_identity=feature_identities[case_id],
        )
        prediction.update(dict(prediction_update or {}))
        payload["provenance"] = {
            **_EVALUATOR_SOURCE_IDENTITY,
            "raw_graph": {
                "artifact_file_sha256": (
                    _sha256_file(raw_graph)
                    if raw_graph_sha256 is None
                    else raw_graph_sha256
                )
            },
            "prediction": prediction,
        }
        payload["provenance"].update(
            dict((evaluator_source_updates_by_case or {}).get(case_id, {}))
        )
        return payload

    monkeypatch.setattr(
        aggregation,
        "load_official_interpbench_evaluation_artifact",
        load_artifact,
    )
    monkeypatch.setattr(
        aggregation,
        "current_evaluator_source_identity",
        lambda: dict(_EVALUATOR_SOURCE_IDENTITY),
    )
    return calls


def test_row_summary_reloads_official_case_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row, _payload = _write_row_summary(tmp_path)
    plan = _plan_for_row(row)
    feature_identities = _feature_identities()
    calls = _install_official_loader_stub(
        monkeypatch,
        tmp_path,
        plan=plan,
        row=row,
        feature_identities=feature_identities,
    )
    observed = aggregation.load_row_summary(
        row,
        plan=plan,
        feature_identities=feature_identities,
    )
    assert observed["case_ids"] == list(canonical_paper_16_case_ids())
    assert calls == list(canonical_paper_16_case_ids())


def test_row_summary_binds_direct_fold_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row, _payload = _write_row_summary(tmp_path)
    row.pop("hpo_summary_file_sha256")
    row.pop("hpo_best_config_file_sha256")
    row["hpo_selection_evidence"] = {
        "arm_name": row["arm_name"],
        "config_idx": row["selected_config_idx"],
        "selected_common_step": row["selected_common_step"],
        "fold_results": [{"result_file_sha256": "4" * 64}],
    }
    plan = _plan_for_row(row)
    feature_identities = _feature_identities()
    _install_official_loader_stub(
        monkeypatch,
        tmp_path,
        plan=plan,
        row=row,
        feature_identities=feature_identities,
    )

    observed = aggregation.load_row_summary(
        row,
        plan=plan,
        feature_identities=feature_identities,
    )
    assert observed["case_ids"] == list(canonical_paper_16_case_ids())

    changed = {"arm_name": "swapped"}
    _install_official_loader_stub(
        monkeypatch,
        tmp_path,
        plan=plan,
        row=row,
        feature_identities=feature_identities,
        prediction_update={"hpo_selection_evidence": changed},
    )
    with pytest.raises(ValueError, match="prediction provenance differs"):
        aggregation.load_row_summary(
            row,
            plan=plan,
            feature_identities=feature_identities,
        )


def test_row_summary_rejects_metrics_not_derived_from_official_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row, _payload = _write_row_summary(
        tmp_path,
        case_auroc=0.5,
        summary_auroc=0.4,
    )
    plan = _plan_for_row(row)
    feature_identities = _feature_identities()
    _install_official_loader_stub(
        monkeypatch,
        tmp_path,
        plan=plan,
        row=row,
        feature_identities=feature_identities,
    )
    with pytest.raises(ValueError, match="macro auroc differs"):
        aggregation.load_row_summary(
            row,
            plan=plan,
            feature_identities=feature_identities,
        )


def test_row_summary_rejects_noncanonical_official_output(
    tmp_path: Path,
) -> None:
    row, _payload = _write_row_summary(tmp_path)
    plan = _plan_for_row(row)
    with pytest.raises(ValueError, match="schema"):
        aggregation.load_row_summary(
            row,
            plan=plan,
            feature_identities=_feature_identities(),
            evaluator_source_identity=dict(_EVALUATOR_SOURCE_IDENTITY),
        )


def test_row_summary_rejects_raw_graph_digest_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row, _payload = _write_row_summary(tmp_path)
    plan = _plan_for_row(row)
    feature_identities = _feature_identities()
    _install_official_loader_stub(
        monkeypatch,
        tmp_path,
        plan=plan,
        row=row,
        feature_identities=feature_identities,
        raw_graph_sha256="0" * 64,
    )
    with pytest.raises(ValueError, match="raw graph is malformed"):
        aggregation.load_row_summary(
            row,
            plan=plan,
            feature_identities=feature_identities,
        )


@pytest.mark.parametrize(
    ("field", "unexpected"),
    (
        ("repository_sha", "f" * 40),
        ("source_tree_sha256", "e" * 64),
    ),
)
def test_row_summary_rejects_mixed_evaluator_sources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    unexpected: str,
) -> None:
    row, _payload = _write_row_summary(tmp_path)
    plan = _plan_for_row(row)
    feature_identities = _feature_identities()
    _install_official_loader_stub(
        monkeypatch,
        tmp_path,
        plan=plan,
        row=row,
        feature_identities=feature_identities,
        evaluator_source_updates_by_case={
            canonical_paper_16_case_ids()[1]: {field: unexpected}
        },
    )
    with pytest.raises(ValueError, match="case .* malformed"):
        aggregation.load_row_summary(
            row,
            plan=plan,
            feature_identities=feature_identities,
        )


@pytest.mark.parametrize(
    "prediction_update",
    (
        {"training_seed": 4},
        {"selected_config_idx": 8},
        {"selected_common_step": 300},
        {"arm_sha256": "0" * 64},
        {"checkpoint_sha256": "0" * 64},
        {
            "feature_identity": {
                "case_ids": ["39"],
                "combined_sha256": "0" * 64,
            },
        },
    ),
    ids=("seed", "config", "step", "arm", "checkpoint", "feature"),
)
def test_row_summary_rejects_swapped_or_tampered_prediction_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prediction_update: Mapping[str, object],
) -> None:
    row, _payload = _write_row_summary(tmp_path)
    plan = _plan_for_row(row)
    feature_identities = _feature_identities()
    _install_official_loader_stub(
        monkeypatch,
        tmp_path,
        plan=plan,
        row=row,
        feature_identities=feature_identities,
        prediction_update=prediction_update,
    )
    with pytest.raises(ValueError, match="prediction provenance differs"):
        aggregation.load_row_summary(
            row,
            plan=plan,
            feature_identities=feature_identities,
        )


def test_row_summary_rejects_boolean_seed_identity(tmp_path: Path) -> None:
    row, payload = _write_row_summary(tmp_path)
    payload["seed"] = False
    Path(row["evaluation_summary_path"]).write_text(
        json.dumps(payload, sort_keys=True),
        encoding="utf-8",
    )
    plan = _plan_for_row(row)
    with pytest.raises(ValueError, match="differs from its plan row"):
        aggregation.load_row_summary(
            row,
            plan=plan,
            feature_identities=_feature_identities(),
            evaluator_source_identity=dict(_EVALUATOR_SOURCE_IDENTITY),
        )


def test_row_summary_rejects_tampered_promotion_provenance(
    tmp_path: Path,
) -> None:
    row, _payload = _write_row_summary(tmp_path)
    plan = _plan_for_row(row)
    promotion_path = Path(str(row["promotion_summary_path"]))
    promotion = json.loads(promotion_path.read_text(encoding="utf-8"))
    promotion["promotion_metadata"]["selected_config_idx"] = 8
    promotion_path.write_text(
        json.dumps(promotion, sort_keys=True),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Promotion summary or checkpoint"):
        aggregation.load_row_summary(
            row,
            plan=plan,
            feature_identities=_feature_identities(),
            evaluator_source_identity=dict(_EVALUATOR_SOURCE_IDENTITY),
        )


def test_row_summary_rejects_incomplete_paper_16_coverage(
    tmp_path: Path,
) -> None:
    row, payload = _write_row_summary(tmp_path)
    payload["cases"].pop(canonical_paper_16_case_ids()[0])
    Path(row["evaluation_summary_path"]).write_text(
        json.dumps(payload, sort_keys=True),
        encoding="utf-8",
    )
    plan = _plan_for_row(row)
    with pytest.raises(ValueError, match="exact paper_16 coverage"):
        aggregation.load_row_summary(
            row,
            plan=plan,
            feature_identities=_feature_identities(),
            evaluator_source_identity=dict(_EVALUATOR_SOURCE_IDENTITY),
        )


def _synthetic_plan_and_summaries() -> tuple[
    dict[str, object], dict[int, dict[str, object]]
]:
    rows: list[dict[str, object]] = []
    summaries: dict[int, dict[str, object]] = {}
    winners: list[dict[str, object]] = []
    case_ids = canonical_paper_16_case_ids()
    arm_indices = (*range(10), *range(12, 20))
    for arm_index in arm_indices:
        arm_name = f"arm_{arm_index:02d}"
        backend = (
            "dagformer"
            if arm_index < 6 or arm_index >= 12
            else "dirgnn"
        )
        winners.append({"arm_name": arm_name})
        for seed in range(5):
            task_index = arm_index * 5 + seed
            row = {
                "array_index": len(rows),
                "task_index": task_index,
                "arm_name": arm_name,
                "backend": backend,
                "seed": seed,
                "selected_config_idx": arm_index,
                "selected_common_step": 250 + arm_index,
                "evaluation_summary_path": f"/runs/summary_{task_index:02d}.json",
            }
            rows.append(row)
            summaries[task_index] = {
                **row,
                "macro_metrics": {
                    "auroc": 0.5 + seed * 0.01,
                    "average_precision": 0.25 + arm_index * 0.01,
                },
                "cases": {
                    case_id: {
                        "auroc": 0.5 + seed * 0.01,
                        "average_precision": 0.25 + arm_index * 0.01,
                    }
                    for case_id in case_ids
                },
            }
    return (
        {
            "science_identity": {
                "hpo_profile": "screening",
                "winners": winners,
            },
            "rows": rows,
        },
        summaries,
    )


def test_complete_aggregate_requires_one_winner_across_each_five_seeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, summaries = _synthetic_plan_and_summaries()
    loaded_task_indices: list[int] = []

    def load_summary(
        row: Mapping[str, object],
        **_kwargs: object,
    ) -> dict[str, object]:
        task_index = int(row["task_index"])
        loaded_task_indices.append(task_index)
        return summaries[task_index]

    monkeypatch.setattr(
        aggregation,
        "load_row_summary",
        load_summary,
    )
    monkeypatch.setattr(
        aggregation,
        "build_runtime_interpbench_sampled_eval_identity",
        lambda **kwargs: {
            "case_ids": list(kwargs["case_ids"]),
            "combined_sha256": "a" * 64,
        },
    )
    monkeypatch.setattr(
        aggregation,
        "current_evaluator_source_identity",
        lambda: dict(_EVALUATOR_SOURCE_IDENTITY),
    )
    observed = aggregation.aggregate(plan)
    expected_task_indices = [*range(50), *range(60, 100)]
    assert observed["arm_count"] == 18
    assert observed["checkpoint_count"] == 90
    assert observed["evaluation_count"] == 1440
    assert observed["campaign_complete"] is True
    assert observed["hpo_profile"] == "screening"
    assert loaded_task_indices == expected_task_indices
    assert sum(
        len(summaries[task_index]["cases"])
        for task_index in loaded_task_indices
    ) == 1440
    summaries[1]["selected_config_idx"] = 99
    with pytest.raises(ValueError, match="one HPO winner"):
        aggregation.aggregate(plan)


def test_aggregate_rejects_evaluator_source_drift_before_writing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, summaries = _synthetic_plan_and_summaries()
    source_identity_calls = 0

    def current_source_identity() -> dict[str, str]:
        nonlocal source_identity_calls
        source_identity_calls += 1
        identity = dict(_EVALUATOR_SOURCE_IDENTITY)
        if source_identity_calls > 1:
            identity["source_tree_sha256"] = "f" * 64
        return identity

    monkeypatch.setattr(
        aggregation,
        "load_evaluation_plan",
        lambda _path: plan,
    )
    monkeypatch.setattr(
        aggregation,
        "load_row_summary",
        lambda row, **_kwargs: summaries[int(row["task_index"])],
    )
    monkeypatch.setattr(
        aggregation,
        "build_runtime_interpbench_sampled_eval_identity",
        lambda **kwargs: {
            "case_ids": list(kwargs["case_ids"]),
            "combined_sha256": "a" * 64,
        },
    )
    monkeypatch.setattr(
        aggregation,
        "current_evaluator_source_identity",
        current_source_identity,
    )
    output = tmp_path / "aggregate.json"

    with pytest.raises(ValueError, match="source changed during validation"):
        aggregation.main(
            [
                "--plan",
                str(tmp_path / "plan.json"),
                "--output",
                str(output),
            ]
        )

    assert source_identity_calls == 2
    assert not output.exists()


def test_aggregate_rejects_non_five_row_geometry() -> None:
    plan, _summaries = _synthetic_plan_and_summaries()
    plan["rows"].pop()
    with pytest.raises(ValueError, match="five rows"):
        aggregation.aggregate(plan)


def test_aggregate_accepts_one_final_arm_without_campaign_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, summaries = _synthetic_plan_and_summaries()
    plan["science_identity"]["winners"] = plan["science_identity"]["winners"][7:8]
    plan["rows"] = plan["rows"][35:40]
    for array_index, row in enumerate(plan["rows"]):
        row["array_index"] = array_index

    monkeypatch.setattr(
        aggregation,
        "load_row_summary",
        lambda row, **_kwargs: summaries[int(row["task_index"])],
    )
    monkeypatch.setattr(
        aggregation,
        "build_runtime_interpbench_sampled_eval_identity",
        lambda **kwargs: {
            "case_ids": list(kwargs["case_ids"]),
            "combined_sha256": "a" * 64,
        },
    )
    monkeypatch.setattr(
        aggregation,
        "current_evaluator_source_identity",
        lambda: dict(_EVALUATOR_SOURCE_IDENTITY),
    )

    observed = aggregation.aggregate(plan)
    assert observed["status"] == "complete"
    assert observed["campaign_complete"] is False
    assert observed["arm_count"] == 1
    assert observed["checkpoint_count"] == 5
    assert observed["evaluation_count"] == 80
    assert observed["arms"][0]["arm_name"] == "arm_07"
