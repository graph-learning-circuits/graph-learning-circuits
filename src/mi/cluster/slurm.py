"""Submitting SLURM jobs and querying their state.

Site-specific settings -- quality of service, account, notifications, and the
Hugging Face offline flag -- are read from the environment at submission time,
falling back to the constants below.
Nothing site-specific is compiled into a script.

Generated batch scripts source ``scripts/cluster_env.sh`` for their
environment setup, so that setup exists once rather than per entrypoint.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Optional

# Quality-of-service, partition, and account have no portable value, so they
# default to empty and their #SBATCH lines are dropped rather than guessed at.
# Pass them per call or set SLURM_QOS, SLURM_PARTITION, and SLURM_ACCOUNT.
DEFAULT_QOS = ""
DEFAULT_ACCOUNT = ""
DEFAULT_MAIL_TYPE = "END,FAIL"
DEFAULT_MAIL_USER = ""
SLURM_FAILURE_STATE_PREFIXES = (
    "BOOT_FAIL",
    "CANCELLED",
    "DEADLINE",
    "FAILED",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "PREEMPTED",
    "REVOKED",
    "SPECIAL_EXIT",
    "TIMEOUT",
)
SLURM_SUCCESS_STATE_PREFIXES = ("COMPLETED",)
SBATCH_SUBMITTED_RE = re.compile(
    r"^Submitted batch job (?P<job_id>\d+)\s*$",
    re.MULTILINE,
)
# SLURM forgets finished and cancelled jobs once they pass MinJobAge, after
# which ``squeue`` emits this exact message. Matching on it alone, rather than
# on any failure, keeps a scheduler or network error from being read as a
# completed job.
SQUEUE_INVALID_JOB_ID_ERROR = "slurm_load_jobs error: Invalid job id specified"


def detect_cluster_environment() -> bool:
    """Return whether the current process appears to run in a SLURM environment."""
    if shutil.which("sbatch") and shutil.which("squeue"):
        try:
            result = subprocess.run(
                ["squeue", "--version"],
                capture_output=True,
                timeout=5,
            )
            if result.returncode == 0:
                return True
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass

    slurm_vars = ("SLURM_JOB_ID", "SLURM_CLUSTER_NAME", "SLURM_CONF")
    return any(var in os.environ for var in slurm_vars)


def _resolve_qos() -> str:
    return os.environ.get("SLURM_QOS", DEFAULT_QOS)


def _resolve_account() -> str:
    return os.environ.get("SLURM_ACCOUNT", DEFAULT_ACCOUNT)


def _resolve_mail_type() -> str:
    return os.environ.get("SLURM_MAIL_TYPE", DEFAULT_MAIL_TYPE)


def _resolve_mail_user() -> str:
    return os.environ.get("SLURM_MAIL_USER", DEFAULT_MAIL_USER)


def _resolve_hf_hub_offline() -> str | None:
    return os.environ.get("SLURM_HF_HUB_OFFLINE")


def get_sbatch_template() -> str:
    """Return the raw sbatch template, with every format key unsubstituted.

    :func:`format_sbatch` is what fills it; this is for callers substituting
    something else.
    """
    return '''#!/bin/bash
#SBATCH -J {job_name}
#SBATCH --output={log_dir}/{log_prefix}_%A_%a.out
{partition_line}
{qos_line}
{account_line}
#SBATCH -c {cpus}
#SBATCH --mem={mem}
{gres_line}
#SBATCH --tmp={tmp}
#SBATCH --mail-type={mail_type}
{mail_user_line}
#SBATCH --array={array_spec}
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
{time_line}
{dependency_line}

export PROJECT_ROOT="{project_dir}"
if ! source "{project_dir}/scripts/cluster_env.sh"; then
    echo "Failed to configure the authenticated cluster environment." >&2
    exit 2
fi
{hf_hub_offline_line}

cd "{project_dir}"

{task_commands}
'''


def format_sbatch(**kwargs) -> str:
    """Fill the sbatch template, taking unsupplied settings from the environment.

    ``qos``, ``account``, ``partition``, ``mail_type``, ``mail_user``,
    ``cpus``, ``mem``, ``tmp``, and ``hf_hub_offline`` each fall back to their
    ``SLURM_*`` variable or a default, and each is rendered into a whole
    ``#SBATCH`` line that is omitted when the value is empty.
    Every remaining format key must be supplied by the caller.
    Raises ``ValueError`` unless one of ``array_spec`` or ``array_max`` is
    given.
    """
    qos = kwargs.pop("qos", None) or _resolve_qos()
    account = kwargs.pop("account", None) or _resolve_account()
    mail_type = kwargs.pop("mail_type", None) or _resolve_mail_type()
    mail_user = kwargs.pop("mail_user", None) or _resolve_mail_user()
    hf_hub_offline = kwargs.pop("hf_hub_offline", None)
    if hf_hub_offline is None:
        hf_hub_offline = _resolve_hf_hub_offline()
    partition = kwargs.pop("partition", None) or os.environ.get(
        "SLURM_PARTITION",
        "",
    )
    time_limit = kwargs.pop("time_limit", None)
    gres = kwargs.pop("gres", None)
    cpus = kwargs.pop("cpus", None) or os.environ.get("SLURM_CPUS_PER_TASK", "16")
    mem = kwargs.pop("mem", None) or os.environ.get("SLURM_MEM", "128G")
    tmp = kwargs.pop("tmp", None) or os.environ.get("SLURM_TMP", "100G")
    array_spec = kwargs.pop("array_spec", None)
    array_max = kwargs.pop("array_max", None)
    if array_spec is None:
        if array_max is None:
            raise ValueError(
                "Expected either array_spec or array_max for sbatch formatting."
            )
        array_spec = f"0-{int(array_max)}"
    kwargs["qos_line"] = f"#SBATCH --qos={qos}" if qos else ""
    kwargs["partition_line"] = f"#SBATCH -p {partition}" if partition else ""
    kwargs["gres_line"] = f"#SBATCH --gres={gres}" if gres else ""
    kwargs["cpus"] = cpus
    kwargs["mem"] = mem
    kwargs["tmp"] = tmp
    kwargs["array_spec"] = array_spec
    kwargs["mail_type"] = mail_type
    kwargs["account_line"] = f"#SBATCH -A {account}" if account else ""
    kwargs["mail_user_line"] = f"#SBATCH --mail-user={mail_user}" if mail_user else ""
    kwargs["time_line"] = f"#SBATCH --time={time_limit}" if time_limit else ""
    kwargs["hf_hub_offline_line"] = (
        f"export HF_HUB_OFFLINE={hf_hub_offline}"
        if hf_hub_offline is not None
        else ""
    )
    return get_sbatch_template().format(**kwargs)


def submit_sbatch(sbatch_path: Path, dry_run: bool = False) -> Optional[str]:
    """Submit a script and return its job ID, or ``None`` under ``dry_run``."""
    cmd = ["sbatch", str(sbatch_path)]

    if dry_run:
        print(f"[DRY RUN] Would run: {' '.join(cmd)}")
        return None

    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Cannot submit SLURM job because sbatch is unavailable."
        ) from exc

    if result.returncode != 0:
        raise RuntimeError(f"sbatch failed: {result.stderr}")

    output = result.stdout.strip()
    match = SBATCH_SUBMITTED_RE.search(output)
    if match is None:
        raise RuntimeError(
            "Could not parse sbatch job ID from stdout. Expected a line matching "
            f"'Submitted batch job <id>'; stdout was: {output!r}"
        )
    job_id = match.group("job_id")
    print(f"Submitted: {sbatch_path.name} -> Job ID: {job_id}")
    return job_id


def slurm_job_status(job_id: str) -> dict[str, str] | None:
    """Return the active SLURM state and reason for one job or array element."""
    if not str(job_id).strip():
        return None
    try:
        result = subprocess.run(
            ["squeue", "-h", "-j", str(job_id), "-o", "%T|%R"],
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Cannot determine whether SLURM job is active because squeue is unavailable."
        ) from exc
    if result.returncode != 0:
        stderr_text = result.stderr.strip() if result.stderr else ""
        if stderr_text == SQUEUE_INVALID_JOB_ID_ERROR:
            # The controller no longer knows this job, so it cannot be active.
            # Report it as inactive (``None``) so enumeration over an in-progress
            # marker pointing at an aged-out job ID degrades to the caller's
            # stale-marker cleanup path instead of crashing the whole driver
            # invocation.
            return None
        raise RuntimeError(
            "Cannot determine whether SLURM job is active because squeue failed: "
            f"{stderr_text if stderr_text else result.returncode}"
        )
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        return None
    state, _, reason = lines[0].partition("|")
    return {"state": state.strip(), "reason": reason.strip()}


def slurm_job_is_active(job_id: str) -> bool:
    """Return whether one SLURM job or array element is still active."""
    return slurm_job_status(job_id) is not None


def wait_for_job(job_id: str, check_interval: int = 60) -> bool:
    """Block until a job reaches a terminal state, then confirm which one.

    A job leaving ``squeue`` says only that it stopped, so the terminal state
    is read back from ``sacct``; otherwise a failure, cancellation, timeout, or
    out-of-memory kill is indistinguishable from success.
    The polling loop belongs inside a small cluster-side job, not on a login
    node.
    """
    print(f"Waiting for job {job_id}...")
    while True:
        try:
            result = subprocess.run(
                ["squeue", "--noheader", "--jobs", str(job_id), "-o", "%T"],
                capture_output=True,
                text=True,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                "Cannot wait for SLURM job because squeue is unavailable."
            ) from exc
        if result.returncode != 0:
            raise RuntimeError(
                "Cannot wait for SLURM job because squeue failed: "
                f"{result.stderr.strip() if result.stderr else result.returncode}"
            )
        active_states = [
            state.strip() for state in result.stdout.splitlines() if state.strip()
        ]
        if not active_states:
            try:
                sacct_result = subprocess.run(
                    [
                        "sacct",
                        "--jobs",
                        str(job_id),
                        "--format=State",
                        "--noheader",
                        "--parsable2",
                    ],
                    capture_output=True,
                    text=True,
                )
            except FileNotFoundError as exc:
                raise RuntimeError(
                    "Cannot determine terminal SLURM job state because sacct is "
                    "unavailable."
                ) from exc
            if sacct_result.returncode != 0:
                detail = (
                    sacct_result.stderr.strip()
                    if sacct_result.stderr
                    else sacct_result.returncode
                )
                raise RuntimeError(
                    "Cannot determine terminal SLURM job state because sacct failed: "
                    f"{detail}"
                )
            states = {
                state.strip()
                for state in sacct_result.stdout.strip().splitlines()
                if state.strip()
            }
            if not states:
                raise RuntimeError(
                    "Cannot determine terminal SLURM job state because sacct returned "
                    f"no accounting states for job {job_id}."
                )
            failed_states = {
                state
                for state in states
                if state.startswith(SLURM_FAILURE_STATE_PREFIXES)
            }
            if failed_states:
                print(f"  Job {job_id} ended with state(s): {failed_states}")
                return False
            if all(state.startswith(SLURM_SUCCESS_STATE_PREFIXES) for state in states):
                print(f"  Job {job_id} completed successfully.")
                return True
            raise RuntimeError(
                "Cannot determine whether SLURM job completed successfully because "
                f"sacct reported non-terminal or unknown state(s): {states}"
            )
        print(
            f"  {len(active_states)} tasks running "
            f"(states: {set(active_states)})..."
        )
        time.sleep(check_interval)


__all__ = [
    "DEFAULT_ACCOUNT",
    "DEFAULT_MAIL_TYPE",
    "DEFAULT_MAIL_USER",
    "DEFAULT_QOS",
    "SLURM_FAILURE_STATE_PREFIXES",
    "SLURM_SUCCESS_STATE_PREFIXES",
    "detect_cluster_environment",
    "format_sbatch",
    "get_sbatch_template",
    "slurm_job_is_active",
    "slurm_job_status",
    "submit_sbatch",
    "wait_for_job",
]
