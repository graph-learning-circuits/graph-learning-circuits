from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.line_graph import launch_log_post_hpo as launcher
from scripts.line_graph.log_post_hpo_contract import PLAN_FILENAME


class _Role:
    def __init__(
        self,
        name: str,
        max_parallel_tasks: int,
        *,
        partition: str,
        qos: str,
    ) -> None:
        self.name = name
        self.max_parallel_tasks = max_parallel_tasks
        self.partition = partition
        self.qos = qos

    def scheduler_resource_argv(self) -> tuple[str, ...]:
        return (
            f"--role={self.name}",
            f"--partition={self.partition}",
            f"--qos={self.qos}",
            "--time=01:00:00",
        )


class _Profile:
    def __init__(
        self,
        *,
        gpu_partition: str = "gpu_highmem,gpu_primary,gpu_secondary",
        qos: str = "normal",
    ) -> None:
        self.environment = SimpleNamespace(
            python_executable="/env/bin/python",
            bootstrap_script=None,
        )
        self.storage = SimpleNamespace(
            data_root="/data/project",
            scratch_environment_variable="SLURM_TMPDIR",
        )
        self._roles = {
            "promotion_gpu": _Role(
                "promotion_gpu",
                4,
                partition=gpu_partition,
                qos=qos,
            ),
            "heldout_eval_gpu": _Role(
                "heldout_eval_gpu",
                3,
                partition=gpu_partition,
                qos=qos,
            ),
            "merge_cpu": _Role(
                "merge_cpu",
                1,
                partition="cpu_partition",
                qos=qos,
            ),
        }

    def role(self, name: str) -> _Role:
        return self._roles[name]

    def sbatch_export_argument(
        self,
        *,
        role_name: str,
        output_root: str,
        launch_state_root: str,
    ) -> str:
        assert output_root == "/runs/post-hpo"
        assert launch_state_root == "/runs/post-hpo"
        return f"--export={role_name}"


def test_job_id_parses_parsable_output_and_rejects_other_text() -> None:
    assert launcher._job_id("12345;cluster\n") == "12345"
    with pytest.raises(launcher.LogPostHPOLaunchError, match="Could not parse"):
        launcher._job_id("Submitted batch job 12345")


def test_write_plan_is_atomic_and_never_overwrites(tmp_path: Path) -> None:
    path = tmp_path / "launch" / PLAN_FILENAME
    launcher._write_plan(path, {"z": 1, "a": [2]})
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": [2], "z": 1}
    assert path.read_bytes().endswith(b"\n")
    assert not list(path.parent.glob(f".{path.name}.*.tmp"))
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        launcher._write_plan(path, {"replacement": True})


def test_submit_reports_scheduler_failure() -> None:
    def runner(*_args, **_kwargs):
        return subprocess.CompletedProcess(
            args=["sbatch"],
            returncode=1,
            stdout="",
            stderr="scheduler unavailable",
        )

    with pytest.raises(launcher.LogPostHPOLaunchError, match="scheduler unavailable"):
        launcher._submit(["sbatch", "worker"], runner=runner)


def test_profile_exports_are_role_specific() -> None:
    assert launcher._export_argument(
        _Profile(),
        role_name="promotion_gpu",
        output_root="/runs/post-hpo",
    ) == "--export=promotion_gpu"


def test_parser_accepts_direct_terminal_arm_selections() -> None:
    parser = launcher.build_parser()
    args = parser.parse_args(
        [
            "--hpo-packet",
            "/runs/hpo/packet.json",
            "--hpo-selection",
            "feature_attention_raw_line_dagformer=21:450",
            "--hpo-profile",
            "screening",
            "--cluster-profile",
            "/profiles/site.json",
            "--output-root",
            "/runs/post-hpo",
        ]
    )
    assert args.hpo_packet == "/runs/hpo/packet.json"
    assert args.hpo_selection == [
        "feature_attention_raw_line_dagformer=21:450"
    ]
    # The disclaimer is the interface, not the phrasing around it: an operator reading
    # this help has to be told that naming an arm here is not the tool ranking it a
    # winner, before they act on the plan it builds. The rest of the flag's help merely
    # describes the flag, so pinning it would break on an improvement and protect
    # nothing. Whitespace is normalized because argparse reflows to the terminal width.
    help_text = " ".join(parser.format_help().split())
    assert "does not derive arm finality or winner ranking" in help_text


def test_submit_plan_uses_one_unthrottled_normal_gpu_dependency_chain() -> None:
    calls: list[list[str]] = []
    job_ids = iter(("101", "102", "103"))

    def runner(argv, **kwargs):
        assert "env" not in kwargs
        calls.append(list(argv))
        return subprocess.CompletedProcess(
            args=argv,
            returncode=0,
            stdout=f"{next(job_ids)};cluster\n",
            stderr="",
        )

    jobs = launcher.submit_plan(
        Path("/runs/post-hpo/post_hpo_plan.json"),
        plan={"rows": [{} for _ in range(50)]},
        profile=_Profile(),
        output_root="/runs/post-hpo",
        runner=runner,
    )

    assert jobs == {"promotion": "101", "evaluation": "102", "merge": "103"}
    assert len(calls) == 3
    promotion, evaluation, merge = calls
    assert "--array=0-49" in promotion
    assert not any(
        argument.startswith("--array=") and "%" in argument
        for argument in promotion
    )
    assert "--role=promotion_gpu" in promotion
    assert "--export=promotion_gpu" in promotion
    assert "--dependency=afterok:101" in evaluation
    assert "--array=0-49" in evaluation
    assert not any(
        argument.startswith("--array=") and "%" in argument
        for argument in evaluation
    )
    assert "--role=heldout_eval_gpu" in evaluation
    assert "--export=heldout_eval_gpu" in evaluation
    assert "--dependency=afterok:102" in merge
    assert "--role=merge_cpu" in merge
    assert "--export=merge_cpu" in merge
    assert all("--no-requeue" in argv for argv in (promotion, evaluation, merge))
    assert all(
        not any(token == "--time" or token.startswith("--time=") for token in argv)
        for argv in (promotion, evaluation, merge)
    )


def test_submit_plan_sizes_arrays_to_finalized_arms() -> None:
    calls: list[list[str]] = []
    job_ids = iter(("201", "202", "203"))

    def runner(argv, **_kwargs):
        calls.append(list(argv))
        return subprocess.CompletedProcess(
            args=argv,
            returncode=0,
            stdout=f"{next(job_ids)};cluster\n",
            stderr="",
        )

    launcher.submit_plan(
        Path("/runs/post-hpo/plans/post_hpo_plan_arms_00-07.json"),
        plan={"rows": [{} for _ in range(10)]},
        profile=_Profile(),
        output_root="/runs/post-hpo",
        runner=runner,
    )

    assert "--array=0-9" in calls[0]
    assert "--array=0-9" in calls[1]


def test_submit_plan_preserves_explicit_devel_array_limits() -> None:
    calls: list[list[str]] = []
    job_ids = iter(("301", "302", "303"))

    def runner(argv, **_kwargs):
        calls.append(list(argv))
        return subprocess.CompletedProcess(
            args=argv,
            returncode=0,
            stdout=f"{next(job_ids)};cluster\n",
            stderr="",
        )

    launcher.submit_plan(
        Path("/runs/post-hpo/post_hpo_plan.json"),
        plan={"rows": [{} for _ in range(10)]},
        profile=_Profile(gpu_partition="gpu_devel"),
        output_root="/runs/post-hpo",
        runner=runner,
    )

    assert "--array=0-9%4" in calls[0]
    assert "--array=0-9%3" in calls[1]


def test_wrapper_keeps_failures_local_and_uses_one_outer_environment() -> None:
    scripts = launcher.repo_root() / "scripts" / "line_graph"
    wrapper = (scripts / "run_log_post_hpo_phase.sbatch").read_text(
        encoding="utf-8"
    )
    environment = (scripts / "log_post_hpo_environment.sh").read_text(
        encoding="utf-8"
    )

    assert "scancel" not in wrapper
    assert '"${MI_CLUSTER_PYTHON_EXECUTABLE}"' in wrapper
    assert "MI_INTERPBENCH_RUNTIME_OVERLAY" not in environment
    assert 'export PYTHONPATH="${project_pythonpath}"' in environment


def test_run_writes_one_plan_without_scheduler_submission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = {
        "plan_path": str(tmp_path / "post-hpo" / PLAN_FILENAME),
        "science_identity": {
            "hpo_profile": "screening",
            "winners": [{} for _ in range(18)],
        },
        "rows": [{} for _ in range(90)],
    }
    monkeypatch.setattr(launcher, "load_cluster_profile", lambda *_args, **_kwargs: _Profile())
    build_kwargs: list[dict[str, object]] = []

    def build_plan(**kwargs):
        build_kwargs.append(kwargs)
        return plan

    monkeypatch.setattr(launcher, "build_plan", build_plan)
    captured: list[tuple[Path, object]] = []
    monkeypatch.setattr(
        launcher,
        "_write_plan",
        lambda path, payload: captured.append((path, payload)),
    )

    result = launcher.run(
        SimpleNamespace(
            hpo_completion="/evidence/hpo.json",
            hpo_summary=[],
            hpo_packet="",
            hpo_selection=[],
            hpo_profile="",
            cluster_profile="/profiles/site.json",
            output_root=str(tmp_path / "post-hpo"),
            runtime_feature_batch_size=8,
            submit=False,
        ),
        runner=lambda *_args, **_kwargs: pytest.fail("Planning must not submit."),
    )

    assert result["submitted"] is False
    assert result["checkpoint_count"] == 90
    assert result["evaluation_count"] == 1440
    assert result["arm_count"] == 18
    assert result["campaign_complete"] is True
    assert captured == [
        (tmp_path / "post-hpo" / PLAN_FILENAME, plan)
    ]
    assert build_kwargs[0]["hpo_packet_path"] is None
    assert build_kwargs[0]["hpo_selections"] == []


def test_run_submits_the_plan_only_when_requested(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = {
        "plan_path": str(tmp_path / "post-hpo" / PLAN_FILENAME),
        "science_identity": {
            "hpo_profile": "full",
            "winners": [{} for _ in range(20)],
        },
        "rows": [{} for _ in range(100)],
    }
    profile = _Profile()
    monkeypatch.setattr(launcher, "load_cluster_profile", lambda *_args, **_kwargs: profile)
    monkeypatch.setattr(launcher, "build_plan", lambda **_kwargs: plan)
    monkeypatch.setattr(launcher, "_write_plan", lambda *_args, **_kwargs: None)
    submitted: list[Path] = []

    def submit_plan(path, **_kwargs):
        submitted.append(path)
        return {"promotion": "1", "evaluation": "2", "merge": "3"}

    monkeypatch.setattr(launcher, "submit_plan", submit_plan)
    result = launcher.run(
        SimpleNamespace(
            hpo_completion="/evidence/hpo.json",
            hpo_summary=[],
            hpo_packet="",
            hpo_selection=[],
            hpo_profile="",
            cluster_profile="/profiles/site.json",
            output_root=str(tmp_path / "post-hpo"),
            runtime_feature_batch_size=8,
            submit=True,
        )
    )

    assert result["submitted"] is True
    assert result["jobs"] == {"promotion": "1", "evaluation": "2", "merge": "3"}
    assert submitted == [tmp_path / "post-hpo" / PLAN_FILENAME]
