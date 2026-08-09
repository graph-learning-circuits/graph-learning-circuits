from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from scripts.line_graph import run_log_workflow as workflow


def _command(argv: list[str]) -> list[str]:
    args = workflow.build_parser().parse_args(argv)
    return workflow.build_delegated_command(args)


def test_hpo_plan_delegates_exact_profiles_without_submission() -> None:
    assert _command(
        [
            "hpo",
            "--hpo-profile",
            "screening",
            "--cluster-profile",
            "/profiles/campaign.json",
            "--run-id",
            "canonical-run",
            "--concurrency",
            "16",
        ]
    ) == [
        sys.executable,
        "-m",
        workflow.HPO_MODULE,
        "--hpo-profile",
        "screening",
        "--cluster-profile",
        "/profiles/campaign.json",
        "--run-id",
        "canonical-run",
        "--concurrency",
        "16",
    ]


def _runtime_command(*, submit: bool) -> list[str]:
    argv = [
        "runtime",
        "--cluster-profile",
        "/profiles/runtime.json",
        "--trained-post-hpo-plan",
        "/results/post-hpo/plan.json",
        "--feature-bank-root",
        "/data/feature-bank",
        "--model-cache-dir",
        "/data/model-cache",
        "--output-root",
        "/results/runtime",
        "--eval-example-count",
        "100",
        "--support-materialize-batch-size",
        "8",
    ]
    if submit:
        argv.append("--submit")
    return _command(argv)


def test_runtime_dry_run_delegates_to_the_single_high_level_workflow() -> None:
    assert _runtime_command(submit=False) == [
        sys.executable,
        "-m",
        workflow.RUNTIME_MODULE,
        "workflow",
        "--cluster-profile",
        "/profiles/runtime.json",
        "--trained-post-hpo-plan",
        "/results/post-hpo/plan.json",
        "--feature-bank-root",
        "/data/feature-bank",
        "--model-cache-dir",
        "/data/model-cache",
        "--output-root",
        "/results/runtime",
        "--eval-example-count",
        "100",
        "--support-materialize-batch-size",
        "8",
    ]


def test_runtime_submit_delegates_to_the_same_high_level_workflow() -> None:
    assert _runtime_command(submit=True)[-1] == "--submit"


@pytest.mark.parametrize("submit", [False, True])
def test_literal_runtime_command_executes_the_high_level_workflow(
    submit: bool,
) -> None:
    calls: list[list[str]] = []

    def run(
        command: list[str],
        *,
        cwd: Path,
        check: bool,
    ) -> subprocess.CompletedProcess[object]:
        assert cwd == Path(workflow.__file__).resolve().parents[2]
        assert check is False
        calls.append(command)
        return subprocess.CompletedProcess(command, 0)

    argv = [
        "runtime",
        "--cluster-profile",
        "/profiles/runtime.json",
        "--trained-post-hpo-plan",
        "/results/post-hpo/plan.json",
        "--feature-bank-root",
        "/data/feature-bank",
        "--model-cache-dir",
        "/data/model-cache",
        "--output-root",
        "/results/runtime",
        "--eval-example-count",
        "100",
        "--support-materialize-batch-size",
        "8",
    ]
    if submit:
        argv.append("--submit")

    assert workflow.main(argv, run_command=run) == 0
    assert calls == [_runtime_command(submit=submit)]


def test_hpo_campaign_forwards_submission_arguments() -> None:
    assert _command(
        [
            "hpo",
            "--hpo-profile",
            "full",
            "--cluster-profile",
            "/profiles/campaign.json",
            "--run-id",
            "canonical-run",
            "--concurrency",
            "16",
            "--submit",
        ]
    )[-3:] == ["--concurrency", "16", "--submit"]


def test_named_gcn_campaign_forwards_exact_selector() -> None:
    assert _command(
        [
            "hpo",
            "--hpo-profile",
            "screening",
            "--campaign",
            "component_dirgnn_gcn",
            "--cluster-profile",
            "/profiles/campaign.json",
            "--run-id",
            "gcn-run",
            "--concurrency",
            "4",
        ]
    ) == [
        sys.executable,
        "-m",
        workflow.HPO_MODULE,
        "--hpo-profile",
        "screening",
        "--campaign",
        "component_dirgnn_gcn",
        "--cluster-profile",
        "/profiles/campaign.json",
        "--run-id",
        "gcn-run",
        "--concurrency",
        "4",
    ]


def test_hpo_rejects_unknown_campaign_selector() -> None:
    with pytest.raises(SystemExit):
        workflow.build_parser().parse_args(
            [
                "hpo",
                "--hpo-profile",
                "screening",
                "--campaign",
                "custom",
                "--cluster-profile",
                "/profiles/campaign.json",
                "--run-id",
                "gcn-run",
                "--concurrency",
                "4",
            ]
        )


def test_post_hpo_plan_is_the_same_canonical_command_without_submit() -> None:
    assert _command(
        [
            "post-hpo",
            "--hpo-completion",
            "/results/hpo_campaign.json",
            "--cluster-profile",
            "/profiles/post-hpo.json",
            "--output-root",
            "/results/post-hpo",
            "--runtime-feature-batch-size",
            "4",
        ]
    ) == [
        sys.executable,
        "-m",
        workflow.POST_HPO_MODULE,
        "--hpo-completion",
        "/results/hpo_campaign.json",
        "--cluster-profile",
        "/profiles/post-hpo.json",
        "--output-root",
        "/results/post-hpo",
        "--runtime-feature-batch-size",
        "4",
    ]


def test_post_hpo_finalized_arms_forward_existing_hpo_artifacts() -> None:
    assert _command(
        [
            "post-hpo",
            "--hpo-summary",
            "/results/arm-0/summary.json",
            "--hpo-summary",
            "/results/arm-7/summary.json",
            "--hpo-profile",
            "screening",
            "--cluster-profile",
            "/profiles/post-hpo.json",
            "--output-root",
            "/results/post-hpo",
        ]
    ) == [
        sys.executable,
        "-m",
        workflow.POST_HPO_MODULE,
        "--hpo-summary",
        "/results/arm-0/summary.json",
        "--hpo-summary",
        "/results/arm-7/summary.json",
        "--hpo-profile",
        "screening",
        "--cluster-profile",
        "/profiles/post-hpo.json",
        "--output-root",
        "/results/post-hpo",
    ]


def test_post_hpo_component_gcn_summaries_use_the_thin_dispatcher() -> None:
    assert _command(
        [
            "post-hpo",
            "--hpo-summary",
            "/results/arm-16/summary.json",
            "--hpo-summary",
            "/results/arm-19/summary.json",
            "--hpo-profile",
            "screening",
            "--cluster-profile",
            "/profiles/post-hpo.json",
            "--output-root",
            "/results/post-hpo",
        ]
    ) == [
        sys.executable,
        "-m",
        workflow.POST_HPO_MODULE,
        "--hpo-summary",
        "/results/arm-16/summary.json",
        "--hpo-summary",
        "/results/arm-19/summary.json",
        "--hpo-profile",
        "screening",
        "--cluster-profile",
        "/profiles/post-hpo.json",
        "--output-root",
        "/results/post-hpo",
    ]


def test_post_hpo_direct_selections_forward_packet_and_common_step() -> None:
    assert _command(
        [
            "post-hpo",
            "--hpo-packet",
            "/results/launch/packet.json",
            "--hpo-selection",
            "feature_attention_raw_line_dagformer=21:450",
            "--hpo-profile",
            "screening",
            "--cluster-profile",
            "/profiles/post-hpo.json",
            "--output-root",
            "/results/post-hpo",
        ]
    ) == [
        sys.executable,
        "-m",
        workflow.POST_HPO_MODULE,
        "--hpo-packet",
        "/results/launch/packet.json",
        "--hpo-selection",
        "feature_attention_raw_line_dagformer=21:450",
        "--hpo-profile",
        "screening",
        "--cluster-profile",
        "/profiles/post-hpo.json",
        "--output-root",
        "/results/post-hpo",
    ]


def test_post_hpo_direct_admission_requires_packet_and_selection() -> None:
    args = workflow.build_parser().parse_args(
        [
            "post-hpo",
            "--hpo-packet",
            "/results/launch/packet.json",
            "--hpo-profile",
            "screening",
            "--cluster-profile",
            "/profiles/post-hpo.json",
            "--output-root",
            "/results/post-hpo",
        ]
    )
    with pytest.raises(workflow.LogWorkflowError, match="requires both"):
        workflow.build_delegated_command(args)


def test_post_hpo_submission_uses_only_explicit_submit() -> None:
    command = _command(
        [
            "post-hpo",
            "--hpo-completion",
            "/results/hpo_campaign.json",
            "--cluster-profile",
            "/profiles/post-hpo.json",
            "--output-root",
            "/results/post-hpo",
            "--submit",
        ]
    )
    assert command[-1] == "--submit"


@pytest.mark.parametrize(
    ("extra_args", "expected_submit", "expected_batch_size"),
    [
        ([], False, 32),
        (["--batch-size", "8", "--submit"], True, 8),
    ],
)
def test_pgexplainer_forwards_to_phase_implementation_lazily(
    monkeypatch: pytest.MonkeyPatch,
    extra_args: list[str],
    expected_submit: bool,
    expected_batch_size: int,
) -> None:
    calls: list[dict[str, object]] = []
    phase_module = ModuleType("scripts.line_graph.run_pg_explainer")

    def run_pgexplainer_workflow(**kwargs: object) -> dict[str, object]:
        calls.append(kwargs)
        return {}

    setattr(phase_module, "run_pgexplainer_workflow", run_pgexplainer_workflow)
    monkeypatch.setitem(
        sys.modules,
        "scripts.line_graph.run_pg_explainer",
        phase_module,
    )

    def runner(
        *_args: object,
        **_kwargs: object,
    ) -> subprocess.CompletedProcess[object]:
        raise AssertionError("PGExplainer phase should own subprocess execution.")

    argv = [
        "pgexplainer",
        "--cluster-profile",
        "/profiles/cluster.json",
        "--feature-bank-root",
        "/data/feature-bank",
        "--model-cache-dir",
        "/data/model-cache",
        "--output-root",
        "/results/pgexplainer",
        *extra_args,
    ]

    assert workflow.main(argv, run_command=runner) == 0
    assert calls == [
        {
            "batch_size": expected_batch_size,
            "cluster_profile": "/profiles/cluster.json",
            "feature_bank_root": "/data/feature-bank",
            "model_cache_dir": "/data/model-cache",
            "output_root": "/results/pgexplainer",
            "runner": runner,
            "submit": expected_submit,
        }
    ]


def test_mib_plans_one_heldout_job_without_importing_or_running_evaluator(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile_calls: list[tuple[object, Path]] = []
    role_calls: list[str] = []
    path_calls: list[tuple[str, str]] = []
    export_calls: list[tuple[str, str, str]] = []
    evaluator_module = workflow.MIB_MODULE
    monkeypatch.delitem(sys.modules, evaluator_module, raising=False)

    profile = SimpleNamespace(
        path=Path("/profiles/cluster.json"),
        sha256="a" * 64,
        storage=SimpleNamespace(persistent_root="/results"),
        role=lambda name: (
            role_calls.append(name)
            or SimpleNamespace(
                gpu_count=1,
                scheduler_resource_argv=lambda: (
                    "--partition=gpu_batch",
                    "--qos=normal",
                    "--cpus-per-task=8",
                    "--mem=64G",
                    "--time=24:00:00",
                    "--gpus=1",
                ),
            )
        ),
        resolve_persistent_path=lambda value, *, context: (
            path_calls.append((value, context))
            or value
        ),
        sbatch_export_argument=lambda *, role_name, output_root, launch_state_root: (
            export_calls.append((role_name, output_root, launch_state_root))
            or "--export=MI_CLUSTER_ROLE=heldout_eval_gpu"
        ),
    )

    def load_profile(
        value: object,
        *,
        repository_root: Path,
    ) -> object:
        profile_calls.append((value, repository_root))
        return profile

    monkeypatch.setattr(workflow, "load_cluster_profile", load_profile)

    def runner(
        *_args: object,
        **_kwargs: object,
    ) -> subprocess.CompletedProcess[object]:
        raise AssertionError("MIB planning must not submit or run the evaluator.")

    arm_name = "feature_attention_raw_line_dagformer"
    argv = [
        "mib",
        "--cluster-profile",
        "/profiles/cluster.json",
        "--feature-bank-root",
        "/data/mib-bank",
        "--task-id",
        "gpt2_ioi",
        "--selected-arm",
        arm_name,
        "--checkpoint",
        f"{arm_name}=/results/checkpoint.pt",
        "--output-dir",
        "/results/mib",
        "--batch-size",
        "2",
        "--n-devices",
        "1",
        "--max-context-edges-per-batch",
        "500000",
        "--no-operator-factor-cache",
        "--memory-profile",
        "--no-progress-log",
    ]

    assert workflow.main(argv, run_command=runner) == 0
    assert profile_calls == [
        (
            "/profiles/cluster.json",
            Path(workflow.__file__).resolve().parents[2],
        )
    ]
    assert role_calls == ["heldout_eval_gpu"]
    assert path_calls == [("/results/mib", "MIB output root")]
    assert export_calls == [
        ("heldout_eval_gpu", "/results/mib", "/results/mib")
    ]
    result = json.loads(capsys.readouterr().out)
    assert result["cluster_profile"] == "/profiles/cluster.json"
    assert result["cluster_profile_sha256"] == "a" * 64
    assert result["output_root"] == "/results/mib"
    assert result["submitted"] is False
    assert "job_id" not in result
    command = result["command"]
    assert command[:7] == [
        "sbatch",
        "--parsable",
        "--no-requeue",
        "--nodes=1",
        "--ntasks=1",
        f"--chdir={Path(workflow.__file__).resolve().parents[2].as_posix()}",
        "--job-name=mi-mib",
    ]
    assert "--partition=gpu_batch" in command
    assert "--qos=normal" in command
    assert "--gpus=1" in command
    assert "--output=/results/mib-%j.out" in command
    assert "--error=/results/mib-%j.err" in command
    assert "--array" not in " ".join(command)
    wrapped_command = next(
        argument.removeprefix("--wrap=")
        for argument in command
        if argument.startswith("--wrap=")
    )
    wrapped_argv = shlex.split(wrapped_command)
    assert wrapped_argv[:3] == ["exec", "/bin/bash", "-c"]
    worker = wrapped_argv[3]
    assert f"-m {workflow.MIB_MODULE}" in worker
    assert "--feature-bank-root /data/mib-bank" in worker
    assert "--task-id gpt2_ioi" in worker
    assert f"--selected-arm {arm_name}" in worker
    assert f"--checkpoint {arm_name}=/results/checkpoint.pt" in worker
    assert "--output-dir /results/mib" in worker
    assert "--batch-size 2" in worker
    assert "--n-devices 1" in worker
    assert "--max-context-edges-per-batch 500000" in worker
    assert "--no-operator-factor-cache" in worker
    assert "--memory-profile" in worker
    assert "--no-progress-log" in worker
    assert "log_hpo_environment.sh" in worker
    assert "MI_CLUSTER_BOOTSTRAP_SHA256" in worker
    assert evaluator_module not in sys.modules


def test_mib_bash_wrapper_preserves_adversarial_evaluator_argument() -> None:
    checkpoint = "arm=/results/check point's.pt"
    evaluator_argv = ("--checkpoint", checkpoint)
    worker = workflow._mib_worker_shell(evaluator_argv)
    wrapped_command = f"exec /bin/bash -c {shlex.quote(worker)}"

    wrapped_argv = shlex.split(wrapped_command)
    assert wrapped_argv == ["exec", "/bin/bash", "-c", worker]
    python_prefix = 'exec "${MI_CLUSTER_PYTHON_EXECUTABLE}" '
    python_argv = shlex.split(
        worker.splitlines()[-1].removeprefix(python_prefix)
    )
    assert python_argv == [
        "-u",
        "-m",
        workflow.MIB_MODULE,
        "--checkpoint",
        checkpoint,
    ]


def test_mib_submit_sends_exact_rendered_job_once(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    role = SimpleNamespace(
        gpu_count=1,
        scheduler_resource_argv=lambda: (
            "--partition=heldout",
            "--qos=normal",
            "--gpus=1",
        ),
    )
    profile = SimpleNamespace(
        path=Path("/profiles/site.json"),
        sha256="b" * 64,
        storage=SimpleNamespace(persistent_root="/results"),
        role=lambda name: role,
        resolve_persistent_path=lambda value, *, context: value,
        sbatch_export_argument=lambda **_kwargs: "--export=PROFILE",
    )
    monkeypatch.setattr(
        workflow,
        "load_cluster_profile",
        lambda *_args, **_kwargs: profile,
    )
    calls: list[tuple[list[str], dict[str, object]]] = []

    def runner(
        command: list[str],
        **kwargs: object,
    ) -> subprocess.CompletedProcess[object]:
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(
            command,
            returncode=0,
            stdout="123456;cluster\n",
            stderr="",
        )

    arm_name = "feature_attention_raw_line_dagformer"
    assert workflow.main(
        [
            "mib",
            "--cluster-profile",
            "/profiles/site.json",
            "--feature-bank-root",
            "/data/mib-bank",
            "--task-id",
            "gpt2_ioi",
            "--selected-arm",
            arm_name,
            "--checkpoint",
            f"{arm_name}=/results/checkpoint.pt",
            "--output-dir",
            "/results/mib",
            "--submit",
        ],
        run_command=runner,
    ) == 0
    assert len(calls) == 1
    command, kwargs = calls[0]
    assert command[0] == "sbatch"
    assert kwargs == {"capture_output": True, "text": True}
    wrapped_command = next(
        argument.removeprefix("--wrap=")
        for argument in command
        if argument.startswith("--wrap=")
    )
    worker = shlex.split(wrapped_command)[3]
    assert "--operator-factor-cache" in worker
    assert "--memory-profile" not in worker
    assert "--progress-log" not in worker
    result = json.loads(capsys.readouterr().out)
    assert result["command"] == command
    assert result["job_id"] == "123456"
    assert result["submitted"] is True


@pytest.mark.parametrize(
    ("completed", "message"),
    [
        (
            subprocess.CompletedProcess(
                ["sbatch"],
                returncode=1,
                stdout="",
                stderr="profile rejected",
            ),
            "profile rejected",
        ),
        (
            subprocess.CompletedProcess(
                ["sbatch"],
                returncode=0,
                stdout="not-a-job-id\n",
                stderr="",
            ),
            "Could not parse MIB job ID",
        ),
    ],
)
def test_mib_submission_fails_closed(
    completed: subprocess.CompletedProcess[object],
    message: str,
) -> None:
    with pytest.raises(RuntimeError, match=message):
        workflow._submit_mib_command(
            ["sbatch"],
            runner=lambda *_args, **_kwargs: completed,
        )


def test_mib_rejects_device_count_outside_heldout_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        workflow,
        "load_cluster_profile",
        lambda *_args, **_kwargs: SimpleNamespace(
            role=lambda _name: SimpleNamespace(gpu_count=1),
        ),
    )
    arm_name = "feature_attention_raw_line_dagformer"

    with pytest.raises(SystemExit):
        workflow.main(
            [
                "mib",
                "--cluster-profile",
                "/profiles/cluster.json",
                "--feature-bank-root",
                "/data/mib-bank",
                "--task-id",
                "gpt2_ioi",
                "--selected-arm",
                arm_name,
                "--checkpoint",
                f"{arm_name}=/results/checkpoint.pt",
                "--output-dir",
                "/results/mib",
                "--n-devices",
                "2",
            ]
        )


@pytest.mark.parametrize("value", ["0", "-1"])
def test_positive_runtime_feature_batch_size_is_required(value: str) -> None:
    with pytest.raises(SystemExit):
        workflow.build_parser().parse_args(
            [
                "post-hpo",
                "--hpo-completion",
                "/results/hpo_campaign.json",
                "--cluster-profile",
                "/profiles/post-hpo.json",
                "--output-root",
                "/results/post-hpo",
                "--runtime-feature-batch-size",
                value,
            ]
        )


def test_main_propagates_delegate_failure_and_uses_repository_root() -> None:
    calls: list[tuple[list[str], Path, bool]] = []

    def fail(
        command: list[str],
        *,
        cwd: Path,
        check: bool,
    ) -> subprocess.CompletedProcess[object]:
        calls.append((command, cwd, check))
        return subprocess.CompletedProcess(command, 7)

    argv = [
        "post-hpo",
        "--hpo-completion",
        "/results/hpo_campaign.json",
        "--cluster-profile",
        "/profiles/post-hpo.json",
        "--output-root",
        "/results/post-hpo",
    ]
    assert workflow.main(argv, run_command=fail) == 7
    assert calls == [
        (
            _command(argv),
            Path(workflow.__file__).resolve().parents[2],
            False,
        )
    ]
