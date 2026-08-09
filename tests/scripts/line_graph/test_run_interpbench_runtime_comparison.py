from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mi.evaluation import interpbench_runtime_comparison as runtime
from scripts.line_graph import run_interpbench_runtime_comparison as cli


class _WorkflowRole:
    def __init__(
        self,
        *,
        gpu_count: int,
        array_chunk_size: int,
        max_parallel_tasks: int,
    ) -> None:
        self.gpu_count = gpu_count
        self.array_chunk_size = array_chunk_size
        self.max_parallel_tasks = max_parallel_tasks

    def scheduler_resource_argv(self) -> list[str]:
        return [
            "--partition=runtime",
            "--qos=normal",
            "--cpus-per-task=4",
            "--mem=16G",
            *(["--gpus=1"] if self.gpu_count else []),
        ]


class _WorkflowProfile:
    def __init__(self, *, persistent_root: Path) -> None:
        self.persistent_root = persistent_root.resolve()
        self._roles = {
            "heldout_eval_gpu": _WorkflowRole(
                gpu_count=1,
                array_chunk_size=2,
                max_parallel_tasks=2,
            ),
            "merge_cpu": _WorkflowRole(
                gpu_count=0,
                array_chunk_size=4,
                max_parallel_tasks=1,
            ),
        }

    def role(self, name: str) -> _WorkflowRole:
        return self._roles[name]

    def resolve_persistent_path(self, value: object, *, context: str) -> str:
        assert context == "Runtime output root"
        resolved = Path(str(value)).resolve()
        resolved.relative_to(self.persistent_root)
        return str(resolved)

    def sbatch_export_argument(
        self,
        *,
        role_name: str,
        output_root: str,
        launch_state_root: str,
    ) -> str:
        assert Path(output_root).is_relative_to(self.persistent_root)
        assert Path(launch_state_root).is_relative_to(self.persistent_root)
        return f"--export=ROLE={role_name}"


def _write_json(path: Path, value: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8", newline="\n")
    return path


def _plan() -> dict[str, object]:
    unsigned = {
        "log_inventory": None,
        "official_release_defaults": (
            runtime.OFFICIAL_RELEASE_BASELINE_SETTINGS.to_dict()
        ),
        "cells": [
            {
                "cell_id": "official__eap__case_3",
                "family": "official",
                "method_id": "eap",
                "case_id": "3",
                "settings": runtime._method_settings("eap"),
            }
        ],
    }
    return {**unsigned, "plan_sha256": runtime.stable_json_sha256(unsigned)}


def _log_plan() -> dict[str, object]:
    unsigned = {
        "log_inventory": {
            "kind": runtime.INITIALIZED_LOG_CHECKPOINT_KIND,
            "identity_sha256": "a" * 64,
        },
        "official_release_defaults": (
            runtime.OFFICIAL_RELEASE_BASELINE_SETTINGS.to_dict()
        ),
        "cells": [
            {
                "cell_id": "log__arm_00__case_3",
                "family": "log",
                "method_id": "log_arm_00",
                "case_id": "3",
                "settings": [
                    {"arm_index": 0, "config_index": 21, "trained": False}
                ],
            }
        ],
    }
    return {**unsigned, "plan_sha256": runtime.stable_json_sha256(unsigned)}


def test_parser_exposes_one_canonical_runtime_workflow() -> None:
    parser = cli.build_parser()

    initialize = parser.parse_args(
        [
            "initialize-log",
            "--component-config-index",
            "0=21",
            "--component-config-index",
            "5=21",
            "--output-root",
            "out",
        ]
    )
    assert initialize.command == "initialize-log"
    assert initialize.component_config_index == [
        (0, 21),
        (5, 21),
    ]
    baseline_plan = parser.parse_args(
        ["plan", "--output", "plan.json"]
    )
    assert baseline_plan.command == "plan"
    assert baseline_plan.checkpoint_manifest is None
    assert baseline_plan.trained_post_hpo_plan is None
    log_plan = parser.parse_args(
        [
            "plan",
            "--checkpoint-manifest",
            "checkpoints.json",
            "--output",
            "plan.json",
        ]
    )
    assert log_plan.checkpoint_manifest == "checkpoints.json"
    trained_plan = parser.parse_args(
        [
            "plan",
            "--trained-post-hpo-plan",
            "post-hpo-plan.json",
            "--output",
            "plan.json",
        ]
    )
    assert trained_plan.trained_post_hpo_plan == "post-hpo-plan.json"
    validate_inputs = parser.parse_args(
        [
            "validate-log-inputs",
            "--checkpoint-manifest",
            "checkpoints.json",
            "--feature-bank-root",
            "feature-bank",
        ]
    )
    assert validate_inputs.command == "validate-log-inputs"


def test_initialize_command_delegates_explicit_component_config_indices(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: dict[str, object] = {}

    def build(**kwargs: object) -> dict[str, object]:
        observed.update(kwargs)
        return {"manifest_sha256": "a" * 64}

    monkeypatch.setattr(cli, "build_initialized_log_checkpoints", build)
    result = cli.main(
        [
            "initialize-log",
            "--component-config-index",
            "0=21",
            "--component-config-index",
            "7=65",
            "--output-root",
            str(tmp_path / "initialized"),
        ]
    )

    assert result == {"manifest_sha256": "a" * 64}
    assert observed == {
        "output_root": str(tmp_path / "initialized"),
        "component_config_indices": {0: 21, 7: 65},
    }


def test_initialize_command_rejects_duplicate_component_arm_indices(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="selected more than once"):
        cli.main(
            [
                "initialize-log",
                "--component-config-index",
                "0=21",
                "--component-config-index",
                "0=18",
                "--output-root",
                str(tmp_path / "initialized"),
            ]
        )


def test_plan_command_builds_baselines_without_a_log_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[object] = []

    def build(*, log_inventory: object) -> dict[str, object]:
        observed.append(log_inventory)
        unsigned = {"cells": []}
        return {
            **unsigned,
            "plan_sha256": runtime.stable_json_sha256(unsigned),
        }

    monkeypatch.setattr(cli, "build_runtime_comparison_plan", build)
    output = tmp_path / "plan.json"
    result = cli.main(["plan", "--output", str(output)])

    assert observed == [None]
    assert json.loads(output.read_text(encoding="utf-8")) == result


def test_plan_command_loads_an_optional_component_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint_path = _write_json(tmp_path / "checkpoints.json", {})
    checkpoint_manifest = {
        "manifest_sha256": "a" * 64,
        "arms": [{"arm_index": 0}],
    }
    observed: list[object] = []
    monkeypatch.setattr(
        cli,
        "load_initialized_log_checkpoints",
        lambda path: checkpoint_manifest,
    )

    def build(*, log_inventory: object) -> dict[str, object]:
        observed.append(log_inventory)
        unsigned = {"cells": []}
        return {
            **unsigned,
            "plan_sha256": runtime.stable_json_sha256(unsigned),
        }

    monkeypatch.setattr(cli, "build_runtime_comparison_plan", build)
    cli.main(
        [
            "plan",
            "--checkpoint-manifest",
            str(checkpoint_path),
            "--output",
            str(tmp_path / "plan.json"),
        ]
    )

    assert observed == [checkpoint_manifest]


def test_validate_log_inputs_delegates_loaded_manifest_and_bank(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint_path = _write_json(tmp_path / "checkpoints.json", {})
    checkpoint_manifest = {
        "manifest_sha256": "a" * 64,
        "arms": [{"arm_index": 0}],
    }
    monkeypatch.setattr(
        cli,
        "load_initialized_log_checkpoints",
        lambda path: checkpoint_manifest,
    )
    observed: list[object] = []

    def validate(**kwargs: object) -> dict[str, object]:
        observed.append(kwargs)
        return {"validated": True, "cell_count": 16}

    monkeypatch.setattr(
        cli,
        "validate_log_runtime_inputs",
        validate,
    )
    feature_bank_root = tmp_path / "feature-bank"
    result = cli.main(
        [
            "validate-log-inputs",
            "--checkpoint-manifest",
            str(checkpoint_path),
            "--feature-bank-root",
            str(feature_bank_root),
        ]
    )

    assert result == {"validated": True, "cell_count": 16}
    assert observed == [
        {
            "log_inventory": checkpoint_manifest,
            "feature_bank_root": str(feature_bank_root),
        }
    ]


def test_run_cell_uses_fresh_children_for_prime_five_cold_and_five_warm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan_path = _write_json(tmp_path / "plan.json", _plan())
    calls: list[tuple[list[str], dict[str, str]]] = []

    def run(
        command: list[str],
        *,
        check: bool,
        env: dict[str, str],
    ) -> object:
        assert check is True
        calls.append((command, env))
        _write_json(
            Path(command[command.index("--output") + 1]),
            {
                "status": "success",
                "cell_id": command[command.index("--cell-id") + 1],
                "role": command[command.index("--role") + 1],
                "cache_regime": command[
                    command.index("--cache-regime") + 1
                ],
                "repetition_index": int(
                    command[command.index("--repetition-index") + 1]
                ),
            },
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(cli.subprocess, "run", run)
    result = cli.main(
        [
            "run-cell",
            "--plan",
            str(plan_path),
            "--cell-id",
            "official__eap__case_3",
            "--model-cache-dir",
            str(tmp_path / "model-cache"),
            "--output-root",
            str(tmp_path / "method-output"),
            "--eval-example-count",
            "100",
            "--support-materialize-batch-size",
            "8",
            "--observations-root",
            str(tmp_path / "observations"),
            "--cache-root",
            str(tmp_path / "cache"),
        ]
    )

    assert result["observation_count"] == 11
    assert result["automatic_retries"] == 0
    assert len(calls) == 11
    assert calls[0][0][1:3] == [
        str(Path(cli.__file__).resolve()),
        "observe",
    ]
    assert "--checkpoint-manifest" not in calls[0][0]
    assert "--feature-bank-root" not in calls[0][0]
    assert calls[0][0][calls[0][0].index("--plan") + 1] == str(
        plan_path.resolve()
    )
    assert calls[0][0][calls[0][0].index("--role") + 1] == "warm_prime"
    warm_cache_roots = {
        environment["MI_CACHE_ROOT"]
        for command, environment in calls
        if command[command.index("--cache-regime") + 1] == "warm"
    }
    cold_cache_roots = {
        environment["MI_CACHE_ROOT"]
        for command, environment in calls
        if command[command.index("--cache-regime") + 1] == "cold"
    }
    assert len(warm_cache_roots) == 1
    assert len(cold_cache_roots) == 5
    for _, environment in calls:
        cache_root = environment["MI_CACHE_ROOT"]
        assert {
            environment[variable]
            for variable in cli._STUDY_CACHE_ENVIRONMENT_VARIABLES
        } == {cache_root}


def test_run_cell_places_optional_checkpoint_manifest_after_plan_value(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan_path = _write_json(tmp_path / "plan.json", _plan())
    checkpoint_path = _write_json(tmp_path / "checkpoints.json", {})
    commands: list[list[str]] = []

    def run(
        command: list[str],
        *,
        check: bool,
        env: dict[str, str],
    ) -> object:
        commands.append(command)
        _write_json(
            Path(command[command.index("--output") + 1]),
            {
                "status": "success",
                "cell_id": command[command.index("--cell-id") + 1],
                "role": command[command.index("--role") + 1],
                "cache_regime": command[
                    command.index("--cache-regime") + 1
                ],
                "repetition_index": int(
                    command[command.index("--repetition-index") + 1]
                ),
            },
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(cli.subprocess, "run", run)
    cli.main(
        [
            "run-cell",
            "--plan",
            str(plan_path),
            "--checkpoint-manifest",
            str(checkpoint_path),
            "--cell-id",
            "official__eap__case_3",
            "--feature-bank-root",
            str(tmp_path / "feature-bank"),
            "--model-cache-dir",
            str(tmp_path / "model-cache"),
            "--output-root",
            str(tmp_path / "method-output"),
            "--eval-example-count",
            "100",
            "--support-materialize-batch-size",
            "8",
            "--observations-root",
            str(tmp_path / "observations"),
            "--cache-root",
            str(tmp_path / "cache"),
        ]
    )

    command = commands[0]
    plan_index = command.index("--plan")
    checkpoint_index = command.index("--checkpoint-manifest")
    assert command[plan_index + 1] == str(plan_path.resolve())
    assert checkpoint_index == plan_index + 2
    assert command[checkpoint_index + 1] == str(checkpoint_path.resolve())
    assert "--feature-bank-root" not in command


def test_run_cell_requires_and_forwards_feature_bank_only_for_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan_path = _write_json(tmp_path / "plan.json", _log_plan())
    checkpoint_path = _write_json(tmp_path / "checkpoints.json", {})
    calls: list[list[str]] = []

    def run(
        command: list[str],
        *,
        check: bool,
        env: dict[str, str],
    ) -> object:
        assert check is True
        calls.append(command)
        _write_json(
            Path(command[command.index("--output") + 1]),
            {
                "status": "success",
                "cell_id": command[command.index("--cell-id") + 1],
                "role": command[command.index("--role") + 1],
                "cache_regime": command[
                    command.index("--cache-regime") + 1
                ],
                "repetition_index": int(
                    command[command.index("--repetition-index") + 1]
                ),
            },
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(cli.subprocess, "run", run)
    argv = [
        "run-cell",
        "--plan",
        str(plan_path),
        "--checkpoint-manifest",
        str(checkpoint_path),
        "--cell-id",
        "log__arm_00__case_3",
        "--model-cache-dir",
        str(tmp_path / "model-cache"),
        "--output-root",
        str(tmp_path / "method-output"),
        "--eval-example-count",
        "100",
        "--support-materialize-batch-size",
        "8",
        "--observations-root",
        str(tmp_path / "observations"),
        "--cache-root",
        str(tmp_path / "cache"),
    ]
    with pytest.raises(ValueError, match="requires --feature-bank-root"):
        cli.main(argv)
    assert calls == []

    feature_bank = tmp_path / "feature-bank"
    result = cli.main(
        [
            *argv,
            "--feature-bank-root",
            str(feature_bank),
        ]
    )

    assert result["observation_count"] == 11
    assert len(calls) == 11
    assert {
        command[command.index("--feature-bank-root") + 1]
        for command in calls
    } == {str(feature_bank.resolve())}


def test_run_cell_requires_fresh_cache_and_successful_warm_prime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan_path = _write_json(tmp_path / "plan.json", _plan())
    calls: list[list[str]] = []

    def run(
        command: list[str],
        *,
        check: bool,
        env: dict[str, str],
    ) -> object:
        assert check is True
        calls.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(cli.subprocess, "run", run)
    argv = [
        "run-cell",
        "--plan",
        str(plan_path),
        "--cell-id",
        "official__eap__case_3",
        "--feature-bank-root",
        str(tmp_path / "feature-bank"),
        "--model-cache-dir",
        str(tmp_path / "model-cache"),
        "--output-root",
        str(tmp_path / "method-output"),
        "--eval-example-count",
        "100",
        "--support-materialize-batch-size",
        "8",
        "--observations-root",
        str(tmp_path / "observations"),
        "--cache-root",
        str(tmp_path / "cache"),
    ]

    with pytest.raises(RuntimeError, match="expected successful observation"):
        cli.main(argv)
    assert len(calls) == 1
    with pytest.raises(FileExistsError, match="cache namespace already exists"):
        cli.main(argv)


def test_observe_delegates_a_baseline_cell_without_log_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan_path = _write_json(tmp_path / "plan.json", _plan())
    monkeypatch.setattr(
        cli,
        "build_official_source_checkout_provenance",
        lambda *args, **kwargs: {"git": {"commit": "c" * 40}},
    )
    observed: dict[str, object] = {}

    def execute(**kwargs: object) -> dict[str, object]:
        observed.update(kwargs)
        return {"status": "success"}

    monkeypatch.setattr(cli, "execute_runtime_observation", execute)
    output = tmp_path / "observation.json"
    result = cli.main(
        [
            "observe",
            "--plan",
            str(plan_path),
            "--cell-id",
            "official__eap__case_3",
            "--model-cache-dir",
            str(tmp_path / "model-cache"),
            "--output-root",
            str(tmp_path / "method-output"),
            "--eval-example-count",
            "100",
            "--support-materialize-batch-size",
            "8",
            "--role",
            "measured",
            "--cache-regime",
            "cold",
            "--repetition-index",
            "1",
            "--output",
            str(output),
        ]
    )

    assert result == {"status": "success"}
    assert observed["log_inventory"] is None
    assert observed["feature_bank_root"] is None
    assert observed["cell_id"] == "official__eap__case_3"
    assert observed["expected_repository_sha"] == "c" * 40
    assert json.loads(output.read_text(encoding="utf-8")) == result


def test_collect_combines_two_observation_roots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _plan()
    plan_path = _write_json(tmp_path / "plan.json", plan)
    baseline_root = tmp_path / "baseline-observations"
    log_root = tmp_path / "log-observations"
    baseline_root.mkdir()
    log_root.mkdir()
    baseline_observation = {"cell_id": "official__eap__case_3"}
    log_observation = {"cell_id": "log__arm_00__case_3"}
    _write_json(baseline_root / "baseline.json", baseline_observation)
    _write_json(log_root / "log.json", log_observation)
    calls: list[object] = []

    def collect(**kwargs: object) -> dict[str, object]:
        calls.append(kwargs)
        return {
            "artifact_kind": runtime.RUNTIME_COLLECTION_KIND,
            "complete": True,
        }

    monkeypatch.setattr(cli, "collect_runtime_observations", collect)
    output_path = tmp_path / "collection.json"
    result = cli.main(
        [
            "collect",
            "--plan",
            str(plan_path),
            "--observations-root",
            str(baseline_root),
            "--observations-root",
            str(log_root),
            "--output",
            str(output_path),
        ]
    )

    assert result["complete"] is True
    assert calls == [
        {
            "plan": plan,
            "observations": [
                baseline_observation,
                log_observation,
            ],
        }
    ]
    assert json.loads(output_path.read_text(encoding="utf-8")) == result


def _workflow_argv(
    *,
    profile_path: Path,
    trained_plan: Path,
    feature_bank_root: Path,
    model_cache_dir: Path,
    output_root: Path,
    submit: bool,
) -> list[str]:
    argv = [
        "workflow",
        "--cluster-profile",
        str(profile_path),
        "--trained-post-hpo-plan",
        str(trained_plan),
        "--feature-bank-root",
        str(feature_bank_root),
        "--model-cache-dir",
        str(model_cache_dir),
        "--output-root",
        str(output_root),
        "--eval-example-count",
        "100",
        "--support-materialize-batch-size",
        "8",
    ]
    if submit:
        argv.append("--submit")
    return argv


def _prepare_workflow_test(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[str], Path]:
    repository_root = tmp_path / "repository"
    repository_root.mkdir()
    persistent_root = tmp_path / "runs"
    persistent_root.mkdir()
    profile_path = _write_json(tmp_path / "profile.json", {})
    trained_plan = _write_json(tmp_path / "post-hpo-plan.json", {})
    feature_bank_root = tmp_path / "feature-bank"
    feature_bank_root.mkdir()
    model_cache_dir = tmp_path / "model-cache"
    model_cache_dir.mkdir()
    output_root = persistent_root / "runtime"
    profile = _WorkflowProfile(persistent_root=persistent_root)
    monkeypatch.setattr(cli, "get_repo_root", lambda: repository_root)
    monkeypatch.setattr(
        cli,
        "load_cluster_profile",
        lambda *_args, **_kwargs: profile,
    )
    monkeypatch.setattr(
        cli,
        "load_trained_log_inventory",
        lambda _path: {"arms": [{"arm_index": 0}]},
    )
    unsigned = {
        "log_inventory": {
            "kind": runtime.TRAINED_LOG_INVENTORY_KIND,
            "identity_sha256": "a" * 64,
        },
        "cells": [
            {"cell_id": f"cell-{index}"}
            for index in range(3)
        ],
    }
    plan = {
        **unsigned,
        "plan_sha256": runtime.stable_json_sha256(unsigned),
    }
    monkeypatch.setattr(
        cli,
        "build_runtime_comparison_plan",
        lambda *, log_inventory: plan,
    )
    return (
        _workflow_argv(
            profile_path=profile_path,
            trained_plan=trained_plan,
            feature_bank_root=feature_bank_root,
            model_cache_dir=model_cache_dir,
            output_root=output_root,
            submit=False,
        ),
        output_root,
    )


def test_workflow_dry_run_plans_validation_arrays_and_collection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    argv, output_root = _prepare_workflow_test(tmp_path, monkeypatch)
    monkeypatch.setattr(
        cli,
        "_submit_runtime_command",
        lambda _command: pytest.fail("Dry-run submitted scheduler work."),
    )

    result = cli.main(argv)

    assert result["submitted"] is False
    assert result["cell_count"] == 3
    assert Path(str(result["plan_path"])) == output_root / "runtime-plan.json"
    commands = result["commands"]
    assert "validate-log-inputs" in commands["validation"][-1]
    assert len(commands["cell_arrays"]) == 2
    assert "run-cell" in commands["cell_arrays"][0][-1]
    assert "--array=0-1%2" in commands["cell_arrays"][0]
    assert "--array=0-0%1" in commands["cell_arrays"][1]
    assert "collect" in commands["collection"][-1]
    assert all(
        not argument.startswith("--time=")
        for command in [
            commands["validation"],
            *commands["cell_arrays"],
            commands["collection"],
        ]
        for argument in command
    )


def test_workflow_submit_binds_validation_arrays_and_collection_dependencies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    argv, _ = _prepare_workflow_test(tmp_path, monkeypatch)
    submitted: list[list[str]] = []

    def submit(command: list[str]) -> str:
        submitted.append(command)
        return str(100 + len(submitted))

    monkeypatch.setattr(cli, "_submit_runtime_command", submit)

    result = cli.main([*argv, "--submit"])

    assert result["submitted"] is True
    assert result["job_ids"] == {
        "validation": "101",
        "cell_arrays": ["102", "103"],
        "collection": "104",
    }
    assert len(submitted) == 4
    assert "--dependency=afterok:101" in submitted[1]
    assert "--dependency=afterok:101" in submitted[2]
    assert "--dependency=afterok:102:103" in submitted[3]
