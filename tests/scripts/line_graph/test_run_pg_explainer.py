from __future__ import annotations

import logging
import subprocess
from argparse import Namespace
from pathlib import Path

import pytest

from scripts.line_graph import run_pg_explainer


def _log_record(level: int, message: str) -> logging.LogRecord:
    return logging.LogRecord(
        name="absl",
        level=level,
        pathname=__file__,
        lineno=1,
        msg=message,
        args=(),
        exc_info=None,
    )


def test_tracr_sequence_map_warning_filter_keeps_only_first_exact_warning() -> None:
    warning_filter = run_pg_explainer._KeepFirstTracrSequenceMapWarning()
    records = [
        _log_record(logging.WARNING, run_pg_explainer._TRACR_SEQUENCE_MAP_WARNING)
        for _ in range(2_401)
    ]

    retained = sum(warning_filter.filter(record) for record in records)

    assert retained == 1


@pytest.mark.parametrize(
    ("level", "message"),
    [
        (logging.ERROR, run_pg_explainer._TRACR_SEQUENCE_MAP_WARNING),
        (logging.CRITICAL, run_pg_explainer._TRACR_SEQUENCE_MAP_WARNING),
        (logging.WARNING, run_pg_explainer._TRACR_SEQUENCE_MAP_WARNING + " extra"),
        (logging.WARNING, "A different warning."),
    ],
)
def test_tracr_sequence_map_warning_filter_preserves_other_records(
    level: int,
    message: str,
) -> None:
    warning_filter = run_pg_explainer._KeepFirstTracrSequenceMapWarning()

    assert warning_filter.filter(_log_record(level, message)) is True
    assert warning_filter.filter(_log_record(level, message)) is True


def test_tracr_sequence_map_warning_filter_installer_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger = logging.Logger("absl")

    class Logging:
        @staticmethod
        def getLogger(name: str) -> logging.Logger:
            assert name == "absl"
            return logger

    monkeypatch.setattr(run_pg_explainer, "logging", Logging)

    run_pg_explainer._install_tracr_sequence_map_warning_filter()
    run_pg_explainer._install_tracr_sequence_map_warning_filter()

    matching_filters = [
        filter_
        for filter_ in logger.filters
        if isinstance(filter_, run_pg_explainer._KeepFirstTracrSequenceMapWarning)
    ]
    assert len(matching_filters) == 1


def test_fit_installs_tracr_warning_filter_before_loading_case(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class InstalledFilter(RuntimeError):
        pass

    def install_filter() -> None:
        raise InstalledFilter

    monkeypatch.setattr(
        run_pg_explainer,
        "_install_tracr_sequence_map_warning_filter",
        install_filter,
    )

    with pytest.raises(InstalledFilter):
        run_pg_explainer._fit_one(Namespace())


class _Role:
    def __init__(
        self,
        name: str,
        *,
        gpu_count: int,
        max_parallel_tasks: int,
        array_chunk_size: int,
    ) -> None:
        self.name = name
        self.gpu_count = gpu_count
        self.max_parallel_tasks = max_parallel_tasks
        self.array_chunk_size = array_chunk_size

    def scheduler_resource_argv(self) -> tuple[str, ...]:
        arguments = [
            f"--partition={self.name}-partition",
            "--qos=normal",
            "--cpus-per-task=4",
            "--mem=32G",
            "--time=02:00:00",
        ]
        if self.gpu_count:
            arguments.append("--gpus=1")
        return tuple(arguments)


class _Profile:
    path = Path("/profiles/site.json")
    sha256 = "b" * 64

    def __init__(self) -> None:
        self.job_environment_validated = False
        self._roles = {
            "hpo_gpu": _Role(
                "hpo",
                gpu_count=1,
                max_parallel_tasks=20,
                array_chunk_size=256,
            ),
            "heldout_eval_gpu": _Role(
                "heldout",
                gpu_count=1,
                max_parallel_tasks=8,
                array_chunk_size=256,
            ),
            "merge_cpu": _Role(
                "merge",
                gpu_count=0,
                max_parallel_tasks=1,
                array_chunk_size=1,
            ),
        }

    def role(self, name: str) -> _Role:
        return self._roles[name]

    def resolve_persistent_path(self, value: str, *, context: str) -> str:
        assert context == "PG output root"
        return value

    def environment_exports(
        self,
        *,
        role_name: str,
        output_root: str,
        launch_state_root: str,
    ) -> dict[str, str]:
        return {
            "MI_CLUSTER_PROFILE": str(self.path),
            "MI_CLUSTER_ROLE": role_name,
            "MI_OUTPUT_ROOT": output_root,
            "MI_LAUNCH_STATE_ROOT": launch_state_root,
        }

    def validate_job_environment(self) -> None:
        self.job_environment_validated = True

    def sbatch_export_argument(
        self,
        *,
        role_name: str,
        output_root: str,
        launch_state_root: str,
    ) -> str:
        assert launch_state_root.endswith("/launch")
        return f"--export=MI_CLUSTER_ROLE={role_name},MI_OUTPUT_ROOT={output_root}"


def test_profile_array_commands_use_role_resources_and_chunks(tmp_path: Path) -> None:
    commands = run_pg_explainer._build_array_commands(
        profile=_Profile(),
        role_name="hpo_gpu",
        phase=run_pg_explainer._HPO_PHASE,
        study="hpo",
        task_count=900,
        plan_path=tmp_path / "plan.json",
        output_dir=tmp_path,
        selection_path=None,
        model_cache_dir=None,
        batch_size=32,
    )

    assert len(commands) == 4
    observed_arrays = [
        next(value for value in command if value.startswith("--array="))
        for command in commands
    ]
    assert observed_arrays == [
        "--array=0-255%20",
        "--array=0-255%20",
        "--array=0-255%20",
        "--array=0-131%20",
    ]
    for command in commands:
        assert "--no-requeue" in command
        assert "--partition=hpo-partition" in command
        assert "--qos=normal" in command
        assert "--time=02:00:00" in command
        assert "--gpus=1" in command
        assert any(
            argument.startswith("--export=MI_CLUSTER_ROLE=hpo_gpu")
            for argument in command
        )


def test_worker_shell_reuses_environment_helper_and_checks_bootstrap() -> None:
    shell = run_pg_explainer._worker_shell(("aggregate-hpo", "--plan", "/run/p.json"))

    assert "log_hpo_environment.sh" in shell
    assert "configure_log_hpo_environment" in shell
    assert "MI_CLUSTER_BOOTSTRAP_SHA256" in shell
    assert "SLURM_RESTART_COUNT" in shell
    assert "-m scripts.line_graph.run_pg_explainer aggregate-hpo" in shell


def test_job_reloads_and_validates_exact_profile_exports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = _Profile()
    exports = profile.environment_exports(
        role_name="hpo_gpu",
        output_root="/runs/pg",
        launch_state_root="/runs/pg/launch",
    )
    for name, value in exports.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(
        run_pg_explainer,
        "load_cluster_profile",
        lambda path, repository_root: profile,
    )

    assert run_pg_explainer._validate_profile_job("hpo_gpu") is profile
    assert profile.job_environment_validated is True


def test_paper_array_cell_loads_selected_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    monkeypatch.setattr(
        run_pg_explainer,
        "_validate_profile_job",
        lambda role_name: object(),
    )
    monkeypatch.setattr(
        run_pg_explainer,
        "_load_selection",
        lambda path: {"selected_config_index": 7},
    )
    monkeypatch.setattr(
        run_pg_explainer,
        "load_hpo_plan",
        lambda path: {"source_commit": "a" * 40},
    )
    monkeypatch.setattr(
        run_pg_explainer,
        "paper_16_tasks",
        lambda **kwargs: [("3", kwargs["selected_config_index"], 4)],
    )
    observed: dict[str, object] = {}

    def fake_fit(args: Namespace) -> int:
        observed.update(vars(args))
        return 0

    monkeypatch.setattr(run_pg_explainer, "_fit_one", fake_fit)
    status = run_pg_explainer._fit_array_cell(
        Namespace(
            study="paper_16",
            task_offset=0,
            plan=tmp_path / "plan.json",
            selection=tmp_path / "selection.json",
            output_dir=tmp_path,
            model_cache_dir=tmp_path / "models",
            batch_size=32,
            device="cuda:0",
        )
    )

    assert status == 0
    assert observed["case_id"] == "3"
    assert observed["seed"] == 4
    assert observed["config_index"] == 7


def test_hpo_array_cell_applies_chunk_offset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "2")
    monkeypatch.setattr(
        run_pg_explainer,
        "_validate_profile_job",
        lambda role_name: object(),
    )
    monkeypatch.setattr(
        run_pg_explainer,
        "load_hpo_plan",
        lambda path: {"source_commit": "a" * 40},
    )
    tasks = [(str(index), index, 0) for index in range(10)]
    monkeypatch.setattr(
        run_pg_explainer,
        "hpo_tasks",
        lambda *args, **kwargs: tasks,
    )
    observed: dict[str, object] = {}

    def fake_fit(args: Namespace) -> int:
        observed.update(vars(args))
        return 0

    monkeypatch.setattr(run_pg_explainer, "_fit_one", fake_fit)
    status = run_pg_explainer._fit_array_cell(
        Namespace(
            study="hpo",
            task_offset=5,
            plan=tmp_path / "plan.json",
            selection=None,
            output_dir=tmp_path,
            model_cache_dir=None,
            batch_size=32,
            device="cuda:0",
        )
    )

    assert status == 0
    assert observed["case_id"] == "7"
    assert observed["config_index"] == 7


def test_workflow_submits_hpo_selection_and_paper_chain(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    profile = _Profile()
    monkeypatch.setattr(
        run_pg_explainer,
        "load_cluster_profile",
        lambda cluster_profile, repository_root: profile,
    )
    plan = {
        "source_commit": "a" * 40,
        "feature_bank_root": str(tmp_path / "bank"),
    }
    monkeypatch.setattr(
        run_pg_explainer,
        "build_hpo_plan",
        lambda **kwargs: plan,
    )
    monkeypatch.setattr(
        run_pg_explainer,
        "_current_commit",
        lambda: "a" * 40,
    )
    monkeypatch.setattr(
        run_pg_explainer,
        "hpo_tasks",
        lambda *args, **kwargs: [
            (str(index), index % 18, 0)
            for index in range(900)
        ],
    )
    monkeypatch.setattr(
        run_pg_explainer,
        "paper_16_tasks",
        lambda **kwargs: [
            (str(case_id), kwargs["selected_config_index"], seed)
            for case_id in range(16)
            for seed in range(5)
        ],
    )
    calls: list[list[str]] = []
    job_ids = iter(("101", "102", "103", "104", "105", "106"))

    def runner(command, **kwargs):
        assert kwargs == {"capture_output": True, "text": True}
        calls.append(list(command))
        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout=f"{next(job_ids)};cluster\n",
            stderr="",
        )

    result = run_pg_explainer.run_pgexplainer_workflow(
        cluster_profile="/profiles/site.json",
        feature_bank_root=tmp_path / "bank",
        model_cache_dir=tmp_path / "models",
        output_root=tmp_path / "run",
        submit=True,
        runner=runner,
    )

    assert result["hpo_job_ids"] == ["101", "102", "103", "104"]
    assert result["aggregate_job_id"] == "105"
    assert result["paper_16_job_ids"] == ["106"]
    assert result["hpo_task_count"] == 900
    assert result["paper_16_task_count"] == 80
    assert "--dependency=afterok:101:102:103:104" in calls[4]
    assert "--partition=merge-partition" in calls[4]
    assert "--dependency=afterok:105" in calls[5]
    assert "--partition=heldout-partition" in calls[5]


def test_submit_command_rejects_non_parsable_scheduler_output() -> None:
    def runner(command, **kwargs):
        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout="Submitted batch job 123\n",
            stderr="",
        )

    with pytest.raises(RuntimeError, match="Could not parse"):
        run_pg_explainer._submit_command(["sbatch"], runner=runner)
