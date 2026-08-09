from __future__ import annotations

import importlib.util
import subprocess
from types import SimpleNamespace

import pytest

from mi.cluster.slurm import (
    detect_cluster_environment,
    format_sbatch,
    slurm_job_is_active,
    slurm_job_status,
    submit_sbatch,
    wait_for_job,
)


def test_cluster_package_exports_only_maintained_surface() -> None:
    import mi.cluster as cluster

    assert cluster.detect_cluster_environment is detect_cluster_environment
    assert cluster.format_sbatch is format_sbatch
    assert not hasattr(cluster, "ClusterClient")
    assert not hasattr(cluster, "ClusterConfig")
    assert not hasattr(cluster, "get_cluster_client")
    assert not hasattr(cluster, "load_cluster_config")
    assert importlib.util.find_spec("mi.cluster.client") is None
    assert importlib.util.find_spec("mi.cluster.config") is None


def test_detect_cluster_environment_returns_false_without_slurm(monkeypatch):
    monkeypatch.setattr("mi.cluster.slurm.shutil.which", lambda _command: None)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("SLURM_CLUSTER_NAME", raising=False)
    monkeypatch.delenv("SLURM_CONF", raising=False)

    assert detect_cluster_environment() is False


def test_detect_cluster_environment_accepts_working_slurm_commands(monkeypatch):
    def fake_run(cmd, capture_output, timeout):
        assert cmd == ["squeue", "--version"]
        assert capture_output is True
        assert timeout == 5
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(
        "mi.cluster.slurm.shutil.which",
        lambda _command: "/usr/bin/sbatch",
    )
    monkeypatch.setattr("mi.cluster.slurm.subprocess.run", fake_run)

    assert detect_cluster_environment() is True


def test_detect_cluster_environment_accepts_slurm_environment(monkeypatch):
    monkeypatch.setattr("mi.cluster.slurm.shutil.which", lambda _command: None)
    monkeypatch.setenv("SLURM_JOB_ID", "2459999")

    assert detect_cluster_environment() is True


def test_detect_cluster_environment_ignores_broken_slurm_commands(monkeypatch):
    def fake_run(cmd, capture_output, timeout):
        assert cmd == ["squeue", "--version"]
        assert capture_output is True
        assert timeout == 5
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(
        "mi.cluster.slurm.shutil.which",
        lambda _command: "/usr/bin/sbatch",
    )
    monkeypatch.setattr("mi.cluster.slurm.subprocess.run", fake_run)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("SLURM_CLUSTER_NAME", raising=False)
    monkeypatch.delenv("SLURM_CONF", raising=False)

    assert detect_cluster_environment() is False


@pytest.mark.parametrize(
    "exc",
    [
        subprocess.TimeoutExpired(["squeue", "--version"], timeout=5),
        FileNotFoundError("squeue"),
    ],
)
def test_detect_cluster_environment_ignores_unusable_slurm_commands(
    monkeypatch,
    exc,
):
    def fake_run(cmd, capture_output, timeout):
        assert cmd == ["squeue", "--version"]
        assert capture_output is True
        assert timeout == 5
        raise exc

    monkeypatch.setattr(
        "mi.cluster.slurm.shutil.which",
        lambda _command: "/usr/bin/sbatch",
    )
    monkeypatch.setattr("mi.cluster.slurm.subprocess.run", fake_run)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("SLURM_CLUSTER_NAME", raising=False)
    monkeypatch.delenv("SLURM_CONF", raising=False)

    assert detect_cluster_environment() is False


def test_format_sbatch_defaults_to_end_and_fail_notifications(monkeypatch):
    monkeypatch.delenv("SLURM_MAIL_TYPE", raising=False)
    monkeypatch.delenv("SLURM_MAIL_USER", raising=False)
    monkeypatch.delenv("SLURM_HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("SLURM_ACCOUNT", raising=False)

    content = format_sbatch(
        job_name="demo",
        log_dir="/tmp",
        log_prefix="demo",
        array_max=0,
        dependency_line="",
        project_dir="/tmp/repo",
        task_commands="echo hi",
    )

    assert "#SBATCH --mail-type=END,FAIL" in content
    assert "#SBATCH --mail-user=" not in content
    assert "#SBATCH -A " not in content
    assert "#SBATCH --array=0-0" in content
    assert "#SBATCH --requeue" in content
    assert 'if ! source "/tmp/repo/scripts/cluster_env.sh"; then' in content
    assert (
        'echo "Failed to configure the authenticated cluster environment." >&2'
        in content
    )
    assert "exit 2" in content
    assert 'export PROJECT_ROOT="/tmp/repo"' in content
    assert "export HF_HUB_OFFLINE=" not in content


def test_format_sbatch_threads_optional_overrides(monkeypatch):
    monkeypatch.setenv("SLURM_HF_HUB_OFFLINE", "1")

    content = format_sbatch(
        job_name="demo",
        log_dir="/tmp",
        log_prefix="demo",
        array_max=0,
        dependency_line="",
        project_dir="/tmp/repo",
        task_commands="echo hi",
        mem="256G",
        cpus="8",
        tmp="200G",
        mail_type="FAIL",
        mail_user="user@example.com",
    )

    assert "#SBATCH -c 8" in content
    assert "#SBATCH --mem=256G" in content
    assert "#SBATCH --tmp=200G" in content
    assert "#SBATCH --mail-type=FAIL" in content
    assert "#SBATCH --mail-user=user@example.com" in content
    assert "export HF_HUB_OFFLINE=1" in content


def test_format_sbatch_accepts_explicit_array_spec() -> None:
    content = format_sbatch(
        job_name="demo",
        log_dir="/tmp",
        log_prefix="demo",
        array_spec="0-15%4",
        dependency_line="",
        project_dir="/tmp/repo",
        task_commands="echo hi",
    )

    assert "#SBATCH --array=0-15%4" in content


def test_format_sbatch_can_omit_gres_line() -> None:
    content = format_sbatch(
        job_name="demo",
        log_dir="/tmp",
        log_prefix="demo",
        array_spec="0-0",
        dependency_line="",
        project_dir="/tmp/repo",
        task_commands="echo hi",
        gres=None,
    )

    assert "#SBATCH --gres=" not in content


def test_format_sbatch_omits_time_line_without_explicit_limit() -> None:
    content = format_sbatch(
        job_name="demo",
        log_dir="/tmp",
        log_prefix="demo",
        array_spec="0-0",
        dependency_line="",
        project_dir="/tmp/repo",
        task_commands="echo hi",
    )

    assert "#SBATCH --time=" not in content


def test_submit_sbatch_returns_parsed_job_id(tmp_path, monkeypatch, capsys):
    sbatch_path = tmp_path / "demo.sbatch"
    calls = []

    def fake_run(cmd, capture_output, text):
        calls.append(
            {
                "cmd": cmd,
                "capture_output": capture_output,
                "text": text,
            }
        )
        return SimpleNamespace(
            returncode=0,
            stdout="Submitted batch job 2459999\n",
            stderr="",
        )

    monkeypatch.setattr("mi.cluster.slurm.subprocess.run", fake_run)

    assert submit_sbatch(sbatch_path) == "2459999"
    assert calls == [
        {
            "cmd": ["sbatch", str(sbatch_path)],
            "capture_output": True,
            "text": True,
        }
    ]
    assert "Submitted: demo.sbatch -> Job ID: 2459999" in capsys.readouterr().out


def test_submit_sbatch_accepts_warning_text_before_valid_submission(
    tmp_path,
    monkeypatch,
):
    sbatch_path = tmp_path / "demo.sbatch"

    def fake_run(cmd, capture_output, text):
        assert cmd == ["sbatch", str(sbatch_path)]
        assert capture_output is True
        assert text is True
        return SimpleNamespace(
            returncode=0,
            stdout=(
                "sbatch: warning: running with default account\n"
                "Submitted batch job 2459999\n"
            ),
            stderr="",
        )

    monkeypatch.setattr("mi.cluster.slurm.subprocess.run", fake_run)

    assert submit_sbatch(sbatch_path) == "2459999"


def test_submit_sbatch_raises_for_malformed_success_stdout(tmp_path, monkeypatch):
    sbatch_path = tmp_path / "demo.sbatch"

    def fake_run(cmd, capture_output, text):
        assert cmd == ["sbatch", str(sbatch_path)]
        assert capture_output is True
        assert text is True
        return SimpleNamespace(
            returncode=0,
            stdout="sbatch: warning: job accepted after scheduler retry\n",
            stderr="",
        )

    monkeypatch.setattr("mi.cluster.slurm.subprocess.run", fake_run)

    with pytest.raises(RuntimeError, match="Could not parse sbatch job ID"):
        submit_sbatch(sbatch_path)


def test_submit_sbatch_dry_run_skips_subprocess(tmp_path, monkeypatch, capsys):
    sbatch_path = tmp_path / "demo.sbatch"

    def fail_run(*_args, **_kwargs):
        raise AssertionError("dry-run must not submit to sbatch")

    monkeypatch.setattr("mi.cluster.slurm.subprocess.run", fail_run)

    assert submit_sbatch(sbatch_path, dry_run=True) is None
    assert f"[DRY RUN] Would run: sbatch {sbatch_path}" in capsys.readouterr().out


def test_submit_sbatch_raises_on_scheduler_failure(tmp_path, monkeypatch):
    sbatch_path = tmp_path / "demo.sbatch"

    def fake_run(cmd, capture_output, text):
        assert cmd == ["sbatch", str(sbatch_path)]
        assert capture_output is True
        assert text is True
        return SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="sbatch: invalid partition",
        )

    monkeypatch.setattr("mi.cluster.slurm.subprocess.run", fake_run)

    with pytest.raises(RuntimeError, match="sbatch: invalid partition"):
        submit_sbatch(sbatch_path)


def test_submit_sbatch_raises_when_sbatch_is_missing(tmp_path, monkeypatch):
    sbatch_path = tmp_path / "demo.sbatch"

    def raise_missing(*_args, **_kwargs):
        raise FileNotFoundError("sbatch")

    monkeypatch.setattr("mi.cluster.slurm.subprocess.run", raise_missing)

    with pytest.raises(RuntimeError, match="sbatch is unavailable"):
        submit_sbatch(sbatch_path)


def test_slurm_job_is_active_returns_true_for_live_job(monkeypatch):
    monkeypatch.setattr(
        "mi.cluster.slurm.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="RUNNING|jn001\n"),
    )

    assert slurm_job_is_active("2459999_0") is True


def test_slurm_job_status_returns_state_and_reason(monkeypatch):
    monkeypatch.setattr(
        "mi.cluster.slurm.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout="PENDING|DependencyNeverSatisfied\n",
        ),
    )

    assert slurm_job_status("2459999_0") == {
        "state": "PENDING",
        "reason": "DependencyNeverSatisfied",
    }


def test_slurm_job_is_active_returns_false_for_missing_job(monkeypatch):
    monkeypatch.setattr(
        "mi.cluster.slurm.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=""),
    )

    assert slurm_job_is_active("2459999_0") is False


def test_slurm_job_is_active_raises_for_scheduler_failure(monkeypatch):
    monkeypatch.setattr(
        "mi.cluster.slurm.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="slurmctld unavailable",
        ),
    )

    with pytest.raises(RuntimeError, match="squeue failed"):
        slurm_job_is_active("2459999_0")


def test_slurm_job_is_active_raises_when_squeue_is_missing(monkeypatch):
    def raise_missing(*_args, **_kwargs):
        raise FileNotFoundError("squeue")

    monkeypatch.setattr("mi.cluster.slurm.subprocess.run", raise_missing)

    with pytest.raises(RuntimeError, match="squeue is unavailable"):
        slurm_job_is_active("2459999_0")


def test_slurm_job_status_returns_none_for_exact_aged_out_job_error(monkeypatch):
    monkeypatch.setattr(
        "mi.cluster.slurm.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="slurm_load_jobs error: Invalid job id specified",
        ),
    )

    assert slurm_job_status("2459999_7") is None


@pytest.mark.parametrize(
    "stderr",
    [
        "prefix: slurm_load_jobs error: Invalid job id specified",
        "slurm_load_jobs error: Invalid job id specified\nslurmctld unavailable",
        "slurm_load_jobs error: Invalid job id specified for requested partition",
        "Invalid job id specified",
    ],
)
def test_slurm_job_status_keeps_near_miss_and_mixed_errors_fatal(
    monkeypatch,
    stderr,
):
    """No broader scheduler failure may be suppressed by phrase matching."""
    monkeypatch.setattr(
        "mi.cluster.slurm.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=1,
            stdout="",
            stderr=stderr,
        ),
    )

    with pytest.raises(RuntimeError, match="squeue failed"):
        slurm_job_status("2459999_7")


def test_wait_for_job_returns_false_for_terminal_failure(monkeypatch, capsys):
    calls = []

    def fake_run(cmd, capture_output, text):
        calls.append(cmd)
        if cmd[:3] == ["squeue", "--noheader", "--jobs"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if cmd[:2] == ["sacct", "--jobs"]:
            return SimpleNamespace(
                returncode=0,
                stdout="FAILED\nFAILED.batch\n",
                stderr="",
            )
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr("mi.cluster.slurm.subprocess.run", fake_run)

    assert wait_for_job("2459999", check_interval=0) is False
    assert calls == [
        ["squeue", "--noheader", "--jobs", "2459999", "-o", "%T"],
        [
            "sacct",
            "--jobs",
            "2459999",
            "--format=State",
            "--noheader",
            "--parsable2",
        ],
    ]
    assert "Job 2459999 ended with state(s):" in capsys.readouterr().out


def test_wait_for_job_returns_true_for_terminal_success(monkeypatch, capsys):
    calls = []

    def fake_run(cmd, capture_output, text):
        calls.append(cmd)
        if cmd[:3] == ["squeue", "--noheader", "--jobs"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if cmd[:2] == ["sacct", "--jobs"]:
            return SimpleNamespace(returncode=0, stdout="COMPLETED\n", stderr="")
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr("mi.cluster.slurm.subprocess.run", fake_run)

    assert wait_for_job("2459999", check_interval=0) is True
    assert calls == [
        ["squeue", "--noheader", "--jobs", "2459999", "-o", "%T"],
        [
            "sacct",
            "--jobs",
            "2459999",
            "--format=State",
            "--noheader",
            "--parsable2",
        ],
    ]
    assert "Job 2459999 completed successfully." in capsys.readouterr().out


def test_wait_for_job_raises_for_squeue_failure(monkeypatch):
    def fake_run(cmd, capture_output, text):
        assert cmd == ["squeue", "--noheader", "--jobs", "2459999", "-o", "%T"]
        assert capture_output is True
        assert text is True
        return SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="squeue: error: slurmctld unavailable",
        )

    monkeypatch.setattr("mi.cluster.slurm.subprocess.run", fake_run)

    with pytest.raises(RuntimeError, match="squeue failed"):
        wait_for_job("2459999", check_interval=0)


def test_wait_for_job_raises_when_squeue_is_missing(monkeypatch):
    def raise_missing(*_args, **_kwargs):
        raise FileNotFoundError("squeue")

    monkeypatch.setattr("mi.cluster.slurm.subprocess.run", raise_missing)

    with pytest.raises(RuntimeError, match="squeue is unavailable"):
        wait_for_job("2459999", check_interval=0)


def test_wait_for_job_raises_for_sacct_failure(monkeypatch):
    def fake_run(cmd, capture_output, text):
        assert capture_output is True
        assert text is True
        if cmd[0] == "squeue":
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if cmd[0] == "sacct":
            return SimpleNamespace(
                returncode=1,
                stdout="",
                stderr="sacct: error: accounting storage is unavailable",
            )
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr("mi.cluster.slurm.subprocess.run", fake_run)

    with pytest.raises(RuntimeError, match="sacct failed"):
        wait_for_job("2459999", check_interval=0)


def test_wait_for_job_raises_when_sacct_is_missing(monkeypatch):
    def fake_run(cmd, capture_output, text):
        assert capture_output is True
        assert text is True
        if cmd[0] == "squeue":
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if cmd[0] == "sacct":
            raise FileNotFoundError("sacct")
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr("mi.cluster.slurm.subprocess.run", fake_run)

    with pytest.raises(RuntimeError, match="sacct is unavailable"):
        wait_for_job("2459999", check_interval=0)


def test_wait_for_job_raises_for_empty_accounting_output(monkeypatch):
    def fake_run(cmd, capture_output, text):
        assert capture_output is True
        assert text is True
        if cmd[0] == "squeue":
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if cmd[0] == "sacct":
            return SimpleNamespace(returncode=0, stdout="\n", stderr="")
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr("mi.cluster.slurm.subprocess.run", fake_run)

    with pytest.raises(RuntimeError, match="no accounting states"):
        wait_for_job("2459999", check_interval=0)


def test_wait_for_job_raises_for_unknown_accounting_state(monkeypatch):
    def fake_run(cmd, capture_output, text):
        assert capture_output is True
        assert text is True
        if cmd[0] == "squeue":
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if cmd[0] == "sacct":
            return SimpleNamespace(returncode=0, stdout="PENDING\n", stderr="")
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr("mi.cluster.slurm.subprocess.run", fake_run)

    with pytest.raises(RuntimeError, match="unknown state"):
        wait_for_job("2459999", check_interval=0)


def test_wait_for_job_polls_active_job_until_terminal_success(monkeypatch, capsys):
    calls = []
    squeue_calls = []
    sleep_intervals = []

    def fake_run(cmd, capture_output, text):
        calls.append(cmd)
        if cmd[:3] == ["squeue", "--noheader", "--jobs"]:
            squeue_calls.append(cmd)
            if len(squeue_calls) == 1:
                return SimpleNamespace(
                    returncode=0,
                    stdout="RUNNING\n",
                    stderr="",
                )
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if cmd[:2] == ["sacct", "--jobs"]:
            return SimpleNamespace(returncode=0, stdout="COMPLETED\n", stderr="")
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr("mi.cluster.slurm.subprocess.run", fake_run)
    monkeypatch.setattr(
        "mi.cluster.slurm.time.sleep",
        lambda interval: sleep_intervals.append(interval),
    )

    assert wait_for_job("2459999", check_interval=7) is True
    assert calls == [
        ["squeue", "--noheader", "--jobs", "2459999", "-o", "%T"],
        ["squeue", "--noheader", "--jobs", "2459999", "-o", "%T"],
        [
            "sacct",
            "--jobs",
            "2459999",
            "--format=State",
            "--noheader",
            "--parsable2",
        ],
    ]
    assert sleep_intervals == [7]
    output = capsys.readouterr().out
    assert "1 tasks running" in output
    assert "RUNNING" in output
    assert "Job 2459999 completed successfully." in output
