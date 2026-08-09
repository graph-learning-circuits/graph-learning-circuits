from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.line_graph import log_post_hpo_array_worker as worker


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stage_timing_payload(
    row: dict[str, object],
    case_ids: tuple[str, ...],
) -> dict[str, object]:
    cases = {
        case_id: {
            "outer_elapsed_s": 1.5,
            "runtime_case_materialization": {
                "schema_version": 1,
                "total_s": 0.5,
                "stages": {"runtime_case_materialization_s": 0.5},
                "metadata": {
                    "case_id": case_id,
                    "materialization_count": 1,
                    "cache_hit_count": 2,
                },
            },
            "prediction_evaluation": {
                "schema_version": 1,
                "total_s": 1.0,
                "stages": {
                    worker.SUPPORT_FEATURE_STAGE: 0.4,
                    worker.PREDICTION_STAGE: 0.5,
                    worker.METRICS_STAGE: 0.1,
                },
                "metadata": {"case_id": case_id},
            },
        }
        for case_id in case_ids
    }
    case_count = len(case_ids)
    return {
        "schema_version": 1,
        "scope": "log_post_hpo_paper_16_evaluation",
        "task_index": row["task_index"],
        "arm_name": row["arm_name"],
        "seed": row["seed"],
        "case_count": case_count,
        "outer_interval": "main_entry_through_paper_16_evaluation",
        "outer_elapsed_s": 12.5,
        "runtime_case_materialization": {
            "schema_version": 1,
            "total_s": 0.5 * case_count,
            "stages": {
                "runtime_case_materialization_s": 0.5 * case_count,
            },
            "metadata": {
                "case_count": case_count,
                "materialization_count": case_count,
                "cache_hit_count": 2 * case_count,
            },
        },
        "prediction_evaluation": {
            "schema_version": 1,
            "total_s": float(case_count),
            "stages": {
                worker.SUPPORT_FEATURE_STAGE: 0.4 * case_count,
                worker.PREDICTION_STAGE: 0.5 * case_count,
                worker.METRICS_STAGE: 0.1 * case_count,
            },
            "metadata": {
                "operation": "prediction_and_official_evaluation",
                "case_count": case_count,
            },
        },
        "cases": cases,
    }


def _write_promotion_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[
    dict[str, object],
    dict[str, object],
    Path,
    Path,
    dict[str, object],
]:
    train_output = tmp_path / "train"
    train_output.mkdir()
    checkpoint = train_output / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    summary_path = tmp_path / "promotion.json"
    row: dict[str, object] = {
        "task_index": 0,
        "arm_name": "arm",
        "backend": "backend",
        "seed": 0,
        "selected_config_idx": 1,
        "selected_common_step": 250,
        "train_output_dir": str(train_output),
        "promotion_summary_path": str(summary_path),
    }
    plan = {"science_identity": {"hpo_profile": "screening"}}
    expected_promotion = {"binding": "expected"}
    monkeypatch.setattr(
        worker,
        "promotion_metadata",
        lambda _plan, _row: expected_promotion,
    )
    payload: dict[str, object] = {
        "schema_version": 1,
        "status": "complete",
        "task_index": 0,
        "arm_name": "arm",
        "backend": "backend",
        "seed": 0,
        "selected_config_idx": 1,
        "selected_common_step": 250,
        "promotion_metadata": expected_promotion,
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": _sha256_file(checkpoint),
    }
    summary_path.write_text(json.dumps(payload), encoding="utf-8")
    return plan, row, checkpoint, summary_path, payload


def test_array_index_requires_allocation_and_planned_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(worker.LogPostHPOWorkerError, match="scheduler allocation"):
        worker._array_index("promotion", task_count=5)

    monkeypatch.setenv("SLURM_JOB_ID", "100")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "4")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert worker._array_index("promotion", task_count=5) == 4

    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "5")
    with pytest.raises(worker.LogPostHPOWorkerError, match="planned row set"):
        worker._array_index("evaluation", task_count=5)


def test_array_index_keeps_merge_outside_the_array(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SLURM_JOB_ID", "100")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    with pytest.raises(worker.LogPostHPOWorkerError, match="not an array"):
        worker._array_index("merge", task_count=5)
    monkeypatch.delenv("SLURM_ARRAY_TASK_ID")
    assert worker._array_index("merge", task_count=5) is None


def test_gpu_phase_rejects_multiple_visible_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SLURM_JOB_ID", "100")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with pytest.raises(worker.LogPostHPOWorkerError, match="one visible GPU"):
        worker._array_index("promotion", task_count=5)


@pytest.mark.parametrize(
    ("backend", "graph_transformation", "graph_connectivity"),
    (
        ("dagformer", "line_digraph", "observed_connectivity"),
        ("dirgnn", "line_digraph", "no_edges"),
    ),
)
def test_promotion_command_binds_exact_modular_selection(
    backend: str,
    graph_transformation: str,
    graph_connectivity: str,
) -> None:
    base_argv = [
        "/env/bin/python",
        "-u",
        "-m",
        "scripts.line_graph.train_inductive_line_graph",
        "--backend",
        backend,
        "--seed",
        "0",
    ]
    modular_selection = {
        "feature_creation": "raw_features",
        "feature_alignment": "feature_attention",
        "graph_transformation": graph_transformation,
        "graph_learning": backend,
        "graph_connectivity": graph_connectivity,
    }

    observed = worker._promotion_training_argv(
        {
            "backend": backend,
            "modular_selection": modular_selection,
            "train_argv": base_argv,
        }
    )

    assert observed[: len(base_argv)] == base_argv
    assert observed[observed.index("--backend") + 1] == (
        modular_selection["graph_learning"]
    )
    for field, option in worker._PROMOTION_MODULAR_ARGUMENTS:
        assert observed[observed.index(option) + 1] == modular_selection[field]


def test_gcn_promotion_command_cannot_silently_use_graphconv() -> None:
    row = {
        "backend": "dirgnn",
        "modular_selection": {
            "feature_creation": "raw_features",
            "feature_alignment": "feature_attention",
            "graph_transformation": "line_digraph",
            "graph_learning": "dirgnn",
            "graph_connectivity": "observed_connectivity",
        },
        "selected_hpo_row": {"config": {"dirgnn_convolution": "gcn"}},
        "train_argv": [
            "/env/bin/python",
            "-m",
            "scripts.line_graph.train_inductive_line_graph",
            "--backend",
            "dirgnn",
            "--dirgnn-convolution",
            "gcn",
        ],
    }
    assert (
        worker._promotion_training_argv(row)[
            row["train_argv"].index("--dirgnn-convolution") + 1
        ]
        == "gcn"
    )

    row["train_argv"][-1] = "graphconv"
    with pytest.raises(
        worker.LogPostHPOWorkerError,
        match="selected DirGNN operator",
    ):
        worker._promotion_training_argv(row)


def test_promotion_modular_mismatch_fails_before_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row = {
        "task_index": 35,
        "backend": "dirgnn",
        "modular_selection": {
            "feature_creation": "raw_features",
            "feature_alignment": "feature_attention",
            "graph_transformation": "line_digraph",
            "graph_learning": "dagformer",
            "graph_connectivity": "no_edges",
        },
        "train_argv": [
            "/env/bin/python",
            "-m",
            "scripts.line_graph.train_inductive_line_graph",
            "--backend",
            "dirgnn",
        ],
        "promotion_summary_path": str(tmp_path / "promotion.json"),
        "train_output_dir": str(tmp_path / "train"),
    }
    monkeypatch.setattr(worker, "plan_array_row", lambda _plan, _index: row)
    monkeypatch.setattr(
        worker,
        "_run",
        lambda *_args, **_kwargs: pytest.fail("training must not run"),
    )

    with pytest.raises(
        worker.LogPostHPOWorkerError,
        match="command or modular selection is malformed",
    ):
        worker._run_promotion({}, 0)


def test_promotion_rejects_partial_existing_output_without_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_output = tmp_path / "train"
    train_output.mkdir()
    row = {
        "task_index": 35,
        "promotion_summary_path": str(tmp_path / "promotion.json"),
        "train_output_dir": str(train_output),
    }
    monkeypatch.setattr(worker, "plan_array_row", lambda _plan, _index: row)
    monkeypatch.setattr(
        worker,
        "_run",
        lambda *_args, **_kwargs: pytest.fail("training must not run"),
    )
    with pytest.raises(
        worker.LogPostHPOWorkerError,
        match="do not match its plan",
    ):
        worker._run_promotion({}, 0)


def test_promotion_reuses_exact_artifacts_and_rejects_checkpoint_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, row, checkpoint, _summary_path, _payload = (
        _write_promotion_artifacts(tmp_path, monkeypatch)
    )
    monkeypatch.setattr(worker, "plan_array_row", lambda _plan, _index: row)
    monkeypatch.setattr(
        worker,
        "_run",
        lambda *_args, **_kwargs: pytest.fail("training must not run"),
    )

    worker._run_promotion(plan, 0)

    checkpoint.write_bytes(b"tampered")
    with pytest.raises(
        worker.LogPostHPOWorkerError,
        match="do not match its plan",
    ):
        worker._run_promotion(plan, 0)


def test_promotion_summary_validates_row_and_checkpoint_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, row, checkpoint, summary_path, payload = _write_promotion_artifacts(
        tmp_path,
        monkeypatch,
    )
    expected_promotion = payload["promotion_metadata"]
    assert worker.validate_promotion_summary(plan, row)["checkpoint_path"] == str(
        checkpoint
    )

    payload["seed"] = False
    summary_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(worker.LogPostHPOWorkerError, match="differs from its row"):
        worker.validate_promotion_summary(plan, row)

    payload["seed"] = 0
    payload["promotion_metadata"] = {"binding": "swapped"}
    summary_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(worker.LogPostHPOWorkerError, match="provenance differs"):
        worker.validate_promotion_summary(plan, row)

    payload["promotion_metadata"] = expected_promotion
    summary_path.write_text(json.dumps(payload), encoding="utf-8")
    checkpoint.write_bytes(b"changed")
    with pytest.raises(worker.LogPostHPOWorkerError, match="checkpoint changed"):
        worker.validate_promotion_summary(plan, row)


def test_evaluation_revalidates_every_official_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    output_dir = tmp_path / "official"
    raw_graph_dir = tmp_path / "raw"
    summary_path = tmp_path / "evaluation_summary.json"
    row = {
        "task_index": 0,
        "arm_name": "arm",
        "backend": "dagformer",
        "seed": 0,
        "selected_config_idx": 1,
        "selected_common_step": 250,
        "promotion_summary_path": str(tmp_path / "promotion.json"),
        "train_output_dir": str(tmp_path / "train"),
        "evaluation_output_dir": str(output_dir),
        "raw_graph_output_dir": str(raw_graph_dir),
        "evaluation_summary_path": str(summary_path),
    }
    plan = {
        "execution_identity": {
            "python_executable": "/env/bin/python",
            "feature_contract": {"runtime_feature_batch_size": 8},
            "storage": {
                "persistent_model_cache_root": str(tmp_path / "models")
            },
        }
    }
    monkeypatch.setattr(worker, "plan_array_row", lambda _plan, _index: row)
    monkeypatch.setattr(
        worker,
        "validate_promotion_summary",
        lambda _plan, _row: {
            "checkpoint_path": str(checkpoint),
            "checkpoint_sha256": _sha256_file(checkpoint),
        },
    )

    def run_evaluation(_command: object, *, surface: str) -> None:
        assert "paper_16 evaluation task" in surface
        output_dir.mkdir()
        raw_graph_dir.mkdir()
        case_ids = worker.canonical_paper_16_case_ids()
        for case_id in case_ids:
            (output_dir / f"{case_id}.json").write_text(
                "{}",
                encoding="utf-8",
            )
            (raw_graph_dir / f"{case_id}.pt").write_bytes(b"graph")
        (output_dir / worker.STAGE_TIMING_FILENAME).write_text(
            json.dumps(_stage_timing_payload(row, tuple(case_ids))) + "\n",
            encoding="utf-8",
        )

    observed_cases: list[str] = []

    def load_case(
        _output_path: Path,
        *,
        case_id: str,
        raw_graph_path: Path,
        evaluator_source_identity: object,
    ) -> dict[str, object]:
        assert raw_graph_path.is_file()
        assert evaluator_source_identity == {
            "repository_sha": "a" * 40,
            "source_tree_sha256": "b" * 64,
        }
        observed_cases.append(case_id)
        return {
            "benchmark": "interpbench",
            "case_id": case_id,
            "curve": {
                "auroc": 0.5,
                "average_precision": 0.25,
            }
        }

    monkeypatch.setattr(worker, "_run", run_evaluation)
    monkeypatch.setattr(worker, "load_official_case_artifact", load_case)
    monkeypatch.setattr(
        worker,
        "current_evaluator_source_identity",
        lambda: {
            "repository_sha": "a" * 40,
            "source_tree_sha256": "b" * 64,
        },
    )
    worker._run_evaluation(plan, tmp_path / "plan.json", 0)
    assert observed_cases == list(worker.canonical_paper_16_case_ids())
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["status"] == "complete"
    assert summary["stage_timing"]["outer_elapsed_s"] == 12.5


@pytest.mark.parametrize(
    "mutate, message",
    [
        (
            lambda payload: payload.__setitem__("scope", "stale_scope"),
            "unexpected contract",
        ),
        (
            lambda payload: payload.__setitem__("task_index", 99),
            "differs from its row",
        ),
        (
            lambda payload: payload.__setitem__("outer_elapsed_s", float("nan")),
            "finite and non-negative",
        ),
        (
            lambda payload: payload["cases"].pop(next(iter(payload["cases"]))),
            "exact paper_16 cases",
        ),
        (
            lambda payload: next(iter(payload["cases"].values()))[
                "prediction_evaluation"
            ]["stages"].pop(worker.METRICS_STAGE),
            "unexpected timing stages",
        ),
        (
            lambda payload: payload["prediction_evaluation"]["stages"].__setitem__(
                worker.PREDICTION_STAGE,
                999.0,
            ),
            "total differs from its stages",
        ),
    ],
)
def test_stage_timing_rejects_stale_or_malformed_records(
    tmp_path: Path,
    mutate,
    message: str,
) -> None:
    row = {"task_index": 0, "arm_name": "arm", "seed": 0}
    case_ids = tuple(worker.canonical_paper_16_case_ids())
    payload = _stage_timing_payload(row, case_ids)
    mutate(payload)
    path = tmp_path / worker.STAGE_TIMING_FILENAME
    path.write_text(json.dumps(payload, allow_nan=True) + "\n", encoding="utf-8")

    with pytest.raises(worker.LogPostHPOWorkerError, match=message):
        worker._load_stage_timing(
            path,
            row=row,
            expected_case_ids=case_ids,
        )


def test_evaluation_reuses_only_plan_matching_existing_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_dir = tmp_path / "official"
    raw_graph_dir = tmp_path / "raw"
    summary_path = tmp_path / "evaluation_summary.json"
    output_dir.mkdir()
    raw_graph_dir.mkdir()
    summary_path.write_text("{}", encoding="utf-8")
    row = {
        "task_index": 35,
        "evaluation_output_dir": str(output_dir),
        "raw_graph_output_dir": str(raw_graph_dir),
        "evaluation_summary_path": str(summary_path),
    }
    broader_plan = {
        "science_identity": {
            "winners": [
                {"arm_name": "earlier_arm"},
                {"arm_name": "later_arm"},
            ]
        }
    }
    feature_identities = {"3": {"combined_sha256": "a" * 64}}
    validation_calls: list[object] = []

    monkeypatch.setattr(
        worker,
        "plan_array_row",
        lambda _plan, _index: row,
    )
    monkeypatch.setattr(
        worker,
        "build_paper_16_feature_identities",
        lambda: feature_identities,
    )

    def validate_existing(
        observed_row: object,
        *,
        plan: object,
        feature_identities: object,
        evaluator_source_identity: object,
    ) -> dict[str, object]:
        validation_calls.append(
            (
                observed_row,
                plan,
                feature_identities,
                evaluator_source_identity,
            )
        )
        return {"status": "complete"}

    monkeypatch.setattr(worker, "load_row_summary", validate_existing)
    monkeypatch.setattr(
        worker,
        "current_evaluator_source_identity",
        lambda: {"repository_sha": "a" * 40},
    )
    monkeypatch.setattr(
        worker,
        "_run",
        lambda *_args, **_kwargs: pytest.fail("evaluation must not run"),
    )

    worker._run_evaluation(broader_plan, tmp_path / "broader_plan.json", 0)
    assert validation_calls == [
        (
            row,
            broader_plan,
            feature_identities,
            {"repository_sha": "a" * 40},
        )
    ]

    def reject_mismatch(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise ValueError("tampered prediction provenance")

    monkeypatch.setattr(worker, "load_row_summary", reject_mismatch)
    with pytest.raises(
        worker.LogPostHPOWorkerError,
        match="do not match its plan",
    ):
        worker._run_evaluation(
            broader_plan,
            tmp_path / "broader_plan.json",
            0,
        )


def test_merge_uses_canonical_output_for_all_component_arms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arm_indices = tuple(range(18))
    plan = {
        "execution_identity": {
            "storage": {"persistent_output_root": str(tmp_path)}
        },
        "science_identity": {"winners": [{} for _ in arm_indices]},
        "rows": [
            {"arm_index": arm_index}
            for arm_index in arm_indices
            for _seed in range(5)
        ],
    }
    writes: list[tuple[Path, object]] = []
    monkeypatch.setattr(worker, "aggregate", lambda _plan: {"status": "complete"})
    monkeypatch.setattr(
        worker,
        "_write_new_json",
        lambda path, payload: writes.append((path, payload)),
    )

    worker._run_merge(plan)

    assert writes == [
        (
            tmp_path / "paper_16_aggregate.json",
            {"status": "complete"},
        )
    ]


def test_worker_failure_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_worker(*_args: object) -> None:
        raise worker.LogPostHPOWorkerError("failed")

    monkeypatch.setattr(worker, "run_worker", fail_worker)
    with pytest.raises(worker.LogPostHPOWorkerError, match="failed"):
        worker.main(["--plan", "plan.json", "--phase", "promotion"])


def test_worker_keeps_checkpoint_and_evaluator_sources_separate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan_path = tmp_path / "plan.json"
    training_plan = {"rows": [{"source": "checkpoint-producer"}]}
    evaluation_plan = {"rows": [{"source": "evaluator"}]}
    loads: list[tuple[str, Path]] = []
    phases: list[tuple[str, object]] = []

    def load_training(path: Path) -> dict[str, object]:
        loads.append(("promotion", path))
        return training_plan

    def load_evaluation(path: Path) -> dict[str, object]:
        loads.append(("evaluation", path))
        return evaluation_plan

    monkeypatch.setattr(worker, "load_plan", load_training)
    monkeypatch.setattr(worker, "load_evaluation_plan", load_evaluation)
    monkeypatch.setattr(
        worker,
        "_run_promotion",
        lambda plan, index: phases.append(("promotion", (plan, index))),
    )
    monkeypatch.setattr(
        worker,
        "_run_evaluation",
        lambda plan, path, index: phases.append(
            ("evaluation", (plan, path, index))
        ),
    )
    monkeypatch.setattr(
        worker,
        "_run_merge",
        lambda plan: phases.append(("merge", plan)),
    )
    monkeypatch.setattr(worker, "_array_index", lambda *_args, **_kwargs: 0)

    worker.run_worker(plan_path, "promotion")
    worker.run_worker(plan_path, "evaluation")
    worker.run_worker(plan_path, "merge")

    assert loads == [
        ("promotion", plan_path),
        ("evaluation", plan_path),
        ("evaluation", plan_path),
    ]
    assert phases == [
        ("promotion", (training_plan, 0)),
        ("evaluation", (evaluation_plan, plan_path, 0)),
        ("merge", evaluation_plan),
    ]
