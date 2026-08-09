#!/usr/bin/env python3
"""Single entry point for the experiment workflows in this repository.

Every subcommand builds a full scheduler plan and prints it; nothing is submitted without --submit.

The three main stages run in order:
  hpo        search hyperparameters under grouped cross-validation
  post-hpo   retrain the selected configurations on the full development set,
             then evaluate them on the held-out pairs
  runtime    measure inference cost against the official baseline methods

pgexplainer and mib are separate evaluations and are not part of that sequence.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
import textwrap
from collections.abc import Callable, Sequence
from pathlib import Path

from mi.cluster import load_cluster_profile
from scripts.line_graph.launch_log_hpo import LOG_HPO_CAMPAIGN_NAMES

HPO_MODULE = "scripts.line_graph.launch_log_hpo"
POST_HPO_MODULE = "scripts.line_graph.launch_log_post_hpo"
MIB_MODULE = "scripts.line_graph.evaluate_mib_line_graph_task"
RUNTIME_MODULE = "scripts.line_graph.run_interpbench_runtime_comparison"

_HPO_PROFILES = ("full", "screening")
# The reported results come from the five-fold, 18-configuration screening
# profile, so that is what an unqualified run gets. The fold count travels with
# the profile and overrides the inert ``n_folds`` default carried by
# config/interpbench_structural_split.json.
_DEFAULT_HPO_PROFILE = "screening"
_JOB_ID_RE = re.compile(r"^[0-9]+$")


class LogWorkflowError(ValueError):
    """Raised when a workflow command is unsafe or incomplete."""


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=textwrap.dedent(__doc__),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    hpo = subparsers.add_parser(
        "hpo",
        help="Plan or submit the hyperparameter search.",
    )
    hpo.add_argument(
        "--hpo-profile",
        choices=_HPO_PROFILES,
        default=_DEFAULT_HPO_PROFILE,
        help=(
            "Search profile. 'screening' (the default) is the five-fold, "
            "18-configuration profile the reported results use. 'full' is the "
            "ten-fold, 96-configuration profile."
        ),
    )
    hpo.add_argument(
        "--campaign",
        choices=LOG_HPO_CAMPAIGN_NAMES,
        default="",
        help="Run one named subset of the grid instead of all of it.",
    )
    hpo.add_argument(
        "--cluster-profile",
        required=True,
        help="Path to the cluster profile JSON, modelled on config/cluster_profile.example.json.",
    )
    hpo.add_argument(
        "--run-id",
        required=True,
        help="Name for this run. It labels the output directory and the scheduler jobs.",
    )
    hpo.add_argument(
        "--concurrency",
        type=_positive_int,
        required=True,
        help="Maximum array tasks to keep running at once.",
    )
    hpo.add_argument(
        "--submit",
        action="store_true",
        help="Submit the jobs. Without it, print the plan and submit nothing.",
    )

    post_hpo = subparsers.add_parser(
        "post-hpo",
        help="Plan or submit retraining of the selected configurations and their held-out evaluation.",
    )
    evidence = post_hpo.add_mutually_exclusive_group(required=True)
    evidence.add_argument(
        "--hpo-completion",
        default="",
        help="Completion record written by the hpo stage. This is the normal input.",
    )
    evidence.add_argument(
        "--hpo-summary",
        action="append",
        default=[],
        help="A finished arm's summary.json. Repeat per arm, instead of --hpo-completion.",
    )
    evidence.add_argument(
        "--hpo-packet",
        default="",
        help="Search launch packet, used with --hpo-selection instead of a completion record.",
    )
    post_hpo.add_argument(
        "--hpo-selection",
        action="append",
        default=[],
        metavar="ARM=CONFIG_IDX:SELECTED_COMMON_STEP",
        help="Name the configuration to retrain for one arm. Repeat per arm; requires --hpo-packet.",
    )
    post_hpo.add_argument(
        "--hpo-profile",
        choices=_HPO_PROFILES,
        default="",
        help=(
            "Search profile that produced the evidence. Leave unset to read it "
            "from the completion record, which is the normal path."
        ),
    )
    post_hpo.add_argument(
        "--cluster-profile",
        required=True,
        help="Path to the cluster profile JSON.",
    )
    post_hpo.add_argument(
        "--output-root",
        required=True,
        help="Directory to write checkpoints, metrics, and the summary into.",
    )
    post_hpo.add_argument(
        "--runtime-feature-batch-size",
        type=_positive_int,
        help="Prompt-pool batch size when features are materialized in memory.",
    )
    post_hpo.add_argument(
        "--submit",
        action="store_true",
        help="Submit the jobs. Without it, print the plan and submit nothing.",
    )

    pgexplainer = subparsers.add_parser(
        "pgexplainer",
        help="Plan or submit the PGExplainer search and its held-out evaluation.",
    )
    pgexplainer.add_argument(
        "--cluster-profile",
        required=True,
        help="Path to the cluster profile JSON.",
    )
    pgexplainer.add_argument(
        "--feature-bank-root",
        required=True,
        help="Root of the cached feature store to read.",
    )
    pgexplainer.add_argument(
        "--model-cache-dir",
        required=True,
        help="Directory holding the downloaded models.",
    )
    pgexplainer.add_argument(
        "--output-root",
        required=True,
        help="Directory to write results into.",
    )
    pgexplainer.add_argument("--batch-size", type=_positive_int, default=32)
    pgexplainer.add_argument(
        "--submit",
        action="store_true",
        help="Submit the jobs. Without it, print the plan and submit nothing.",
    )

    mib = subparsers.add_parser(
        "mib",
        help="Plan or submit the evaluation of selected checkpoints on one MIB task.",
    )
    mib.add_argument(
        "--cluster-profile",
        required=True,
        help="Path to the cluster profile JSON.",
    )
    mib.add_argument(
        "--feature-bank-root",
        required=True,
        help="Root of the cached feature store to read.",
    )
    mib.add_argument(
        "--task-id",
        required=True,
        help="MIB task to evaluate on.",
    )
    mib.add_argument(
        "--selected-arm",
        dest="selected_arms",
        action="append",
        required=True,
        help="One arm name from the selected set. Repeat for every arm in the set.",
    )
    mib.add_argument(
        "--checkpoint",
        dest="checkpoints",
        action="append",
        required=True,
        metavar="ARM_NAME=PATH",
        help="Checkpoint to evaluate for one arm. Repeat per arm.",
    )
    mib.add_argument(
        "--output-dir",
        required=True,
        help="Directory to write results into.",
    )
    mib.add_argument("--device", default="cuda:0")
    mib.add_argument("--batch-size", type=_positive_int, default=1)
    mib.add_argument(
        "--n-devices",
        type=_positive_int,
        default=1,
        help="GPU count. Must match the allocation the cluster profile requests.",
    )
    mib.add_argument(
        "--max-context-edges-per-batch",
        type=_positive_int,
        help="Cap the edges streamed per batch. Omit to use the checkpoint's own setting.",
    )
    mib.add_argument(
        "--operator-factor-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cache the raw operator factors. Disable to run in less memory; scores are unchanged.",
    )
    mib.add_argument(
        "--memory-profile",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Record per-device memory use during evaluation.",
    )
    mib.add_argument(
        "--progress-log",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Print per-case progress as evaluation runs.",
    )
    mib.add_argument(
        "--submit",
        action="store_true",
        help="Submit the jobs. Without it, print the plan and submit nothing.",
    )

    runtime = subparsers.add_parser(
        "runtime",
        help="Plan or submit the InterpBench runtime comparison against the baselines.",
    )
    runtime.add_argument(
        "--cluster-profile",
        required=True,
        help="Path to the cluster profile JSON.",
    )
    runtime.add_argument(
        "--trained-post-hpo-plan",
        required=True,
        help="Plan from the post-hpo stage, whose first-seed checkpoints have finished.",
    )
    runtime.add_argument(
        "--feature-bank-root",
        required=True,
        help="Root of the cached feature store to read.",
    )
    runtime.add_argument(
        "--model-cache-dir",
        required=True,
        help="Directory holding the downloaded models.",
    )
    runtime.add_argument(
        "--output-root",
        required=True,
        help="Directory to write timing observations into.",
    )
    runtime.add_argument(
        "--eval-example-count",
        type=_positive_int,
        required=True,
        help="Prompts to score per case when timing a method.",
    )
    runtime.add_argument(
        "--support-materialize-batch-size",
        type=_positive_int,
        required=True,
        help="Batch size for building the support features a timed run needs.",
    )
    runtime.add_argument(
        "--submit",
        action="store_true",
        help="Submit the jobs. Without it, print the plan and submit nothing.",
    )

    return parser


def _append_option(argv: list[str], name: str, value: object) -> None:
    if value not in (None, ""):
        argv.extend((name, str(value)))


def _hpo_argv(args: argparse.Namespace) -> list[str]:
    argv = [
        "--hpo-profile",
        args.hpo_profile,
    ]
    _append_option(argv, "--campaign", args.campaign)
    argv.extend(
        (
            "--cluster-profile",
            args.cluster_profile,
            "--run-id",
            args.run_id,
            "--concurrency",
            str(args.concurrency),
        )
    )
    if args.submit:
        argv.append("--submit")
    return argv


def _post_hpo_argv(args: argparse.Namespace) -> list[str]:
    argv: list[str] = []
    if bool(args.hpo_packet) != bool(args.hpo_selection):
        raise LogWorkflowError(
            "Direct post-HPO admission requires both --hpo-packet and at "
            "least one --hpo-selection."
        )
    if args.hpo_completion:
        argv.extend(("--hpo-completion", args.hpo_completion))
    elif args.hpo_packet:
        argv.extend(("--hpo-packet", args.hpo_packet))
        for selection in args.hpo_selection:
            argv.extend(("--hpo-selection", selection))
        _append_option(argv, "--hpo-profile", args.hpo_profile)
    else:
        for summary in args.hpo_summary:
            argv.extend(("--hpo-summary", summary))
        _append_option(argv, "--hpo-profile", args.hpo_profile)
    argv.extend(
        (
            "--cluster-profile",
            args.cluster_profile,
            "--output-root",
            args.output_root,
        )
    )
    _append_option(
        argv,
        "--runtime-feature-batch-size",
        args.runtime_feature_batch_size,
    )
    if args.submit:
        argv.append("--submit")
    return argv


def _runtime_argv(args: argparse.Namespace) -> list[str]:
    argv = [
        "workflow",
        "--cluster-profile",
        args.cluster_profile,
        "--trained-post-hpo-plan",
        args.trained_post_hpo_plan,
        "--feature-bank-root",
        args.feature_bank_root,
        "--model-cache-dir",
        args.model_cache_dir,
        "--output-root",
        args.output_root,
        "--eval-example-count",
        str(args.eval_example_count),
        "--support-materialize-batch-size",
        str(args.support_materialize_batch_size),
    ]
    if args.submit:
        argv.append("--submit")
    return argv


def _append_boolean_option(
    argv: list[str],
    name: str,
    value: bool | None,
) -> None:
    if value is None:
        return
    argv.append(name if value else f"--no-{name.removeprefix('--')}")


def _mib_evaluator_argv(
    args: argparse.Namespace,
    *,
    output_dir: Path,
) -> list[str]:
    argv = [
        "--feature-bank-root",
        Path(args.feature_bank_root).as_posix(),
        "--task-id",
        args.task_id,
    ]
    for arm_name in args.selected_arms:
        argv.extend(("--selected-arm", arm_name))
    for checkpoint in args.checkpoints:
        argv.extend(("--checkpoint", checkpoint))
    argv.extend(
        (
            "--output-dir",
            output_dir.as_posix(),
            "--device",
            args.device,
            "--batch-size",
            str(args.batch_size),
            "--n-devices",
            str(args.n_devices),
        )
    )
    _append_option(
        argv,
        "--max-context-edges-per-batch",
        args.max_context_edges_per_batch,
    )
    _append_boolean_option(
        argv,
        "--operator-factor-cache",
        args.operator_factor_cache,
    )
    _append_boolean_option(argv, "--memory-profile", args.memory_profile)
    _append_boolean_option(argv, "--progress-log", args.progress_log)
    return argv


def _mib_worker_shell(evaluator_argv: Sequence[str]) -> str:
    command = shlex.join(
        [
            "-u",
            "-m",
            MIB_MODULE,
            *[str(argument) for argument in evaluator_argv],
        ]
    )
    return "\n".join(
        [
            "set -Eeuo pipefail",
            ': "${SLURM_JOB_ID:?A SLURM allocation is required.}"',
            'if [ "${SLURM_RESTART_COUNT:-0}" != "0" ]; then',
            '  echo "Restarted MIB jobs require manual review." >&2',
            "  exit 2",
            "fi",
            'export PROJECT_ROOT="$(pwd -P)"',
            'if [ -n "${MI_CLUSTER_BOOTSTRAP_SCRIPT:-}" ]; then',
            '  observed_bootstrap_sha="$(',
            '    "${MI_CLUSTER_PYTHON_EXECUTABLE}" -c '
            "'import hashlib, pathlib, sys; "
            "print(hashlib.sha256("
            "pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' "
            '"${MI_CLUSTER_BOOTSTRAP_SCRIPT}"',
            "  )\"",
            '  if [ "${observed_bootstrap_sha}" != '
            '"${MI_CLUSTER_BOOTSTRAP_SHA256:-}" ]; then',
            '    echo "Cluster bootstrap script changed after MIB submission." >&2',
            "    exit 2",
            "  fi",
            "fi",
            'source "${PROJECT_ROOT}/scripts/line_graph/log_hpo_environment.sh"',
            "configure_log_hpo_environment",
            f'exec "${{MI_CLUSTER_PYTHON_EXECUTABLE}}" {command}',
        ]
    )


def _mib_sbatch_command(
    args: argparse.Namespace,
    *,
    profile: object,
    role: object,
    output_dir: Path,
) -> list[str]:
    evaluator_argv = _mib_evaluator_argv(args, output_dir=output_dir)
    repository_root = Path(__file__).resolve().parents[2]
    log_prefix = Path(profile.storage.persistent_root) / "mib-%j"
    return [
        "sbatch",
        "--parsable",
        "--no-requeue",
        "--nodes=1",
        "--ntasks=1",
        f"--chdir={repository_root.as_posix()}",
        "--job-name=mi-mib",
        *role.scheduler_resource_argv(),
        profile.sbatch_export_argument(
            role_name="heldout_eval_gpu",
            output_root=output_dir.as_posix(),
            launch_state_root=output_dir.as_posix(),
        ),
        f"--output={log_prefix.as_posix()}.out",
        f"--error={log_prefix.as_posix()}.err",
        (
            "--wrap=exec /bin/bash -c "
            f"{shlex.quote(_mib_worker_shell(evaluator_argv))}"
        ),
    ]


def _submit_mib_command(
    command: Sequence[str],
    *,
    runner: Callable[..., subprocess.CompletedProcess[object]],
) -> str:
    completed = runner(
        list(command),
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        detail = (
            completed.stderr.strip()
            if isinstance(completed.stderr, str) and completed.stderr.strip()
            else str(completed.returncode)
        )
        raise RuntimeError(f"MIB sbatch submission failed: {detail}")
    job_id = str(completed.stdout).strip().split(";", 1)[0]
    if _JOB_ID_RE.fullmatch(job_id) is None:
        raise RuntimeError(
            "Could not parse MIB job ID from sbatch --parsable output: "
            f"{completed.stdout!r}."
        )
    return job_id


def _run_mib(
    args: argparse.Namespace,
    *,
    runner: Callable[..., subprocess.CompletedProcess[object]],
) -> dict[str, object]:
    profile = load_cluster_profile(
        args.cluster_profile,
        repository_root=Path(__file__).resolve().parents[2],
    )
    role = profile.role("heldout_eval_gpu")
    if int(args.n_devices) != int(role.gpu_count):
        raise LogWorkflowError(
            "MIB --n-devices must equal the heldout_eval_gpu profile allocation: "
            f"requested={int(args.n_devices)}, allocated={int(role.gpu_count)}."
        )
    output_dir = Path(
        profile.resolve_persistent_path(
            str(args.output_dir),
            context="MIB output root",
        )
    )
    command = _mib_sbatch_command(
        args,
        profile=profile,
        role=role,
        output_dir=output_dir,
    )
    result: dict[str, object] = {
        "cluster_profile": str(profile.path),
        "cluster_profile_sha256": profile.sha256,
        "command": command,
        "output_root": output_dir.as_posix(),
        "submitted": bool(args.submit),
    }
    if args.submit:
        result["job_id"] = _submit_mib_command(command, runner=runner)
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def build_delegated_command(args: argparse.Namespace) -> list[str]:
    """Build one child command without reproducing stage implementation."""
    if args.command == "hpo":
        module = HPO_MODULE
        delegated_argv = _hpo_argv(args)
    elif args.command == "post-hpo":
        module = POST_HPO_MODULE
        delegated_argv = _post_hpo_argv(args)
    elif args.command == "runtime":
        module = RUNTIME_MODULE
        delegated_argv = _runtime_argv(args)
    else:
        raise LogWorkflowError(f"Unsupported workflow command {args.command!r}.")
    return [sys.executable, "-m", module, *delegated_argv]


def main(
    argv: Sequence[str] | None = None,
    *,
    run_command: Callable[..., subprocess.CompletedProcess[object]] | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    runner = subprocess.run if run_command is None else run_command
    if args.command == "pgexplainer":
        from scripts.line_graph.run_pg_explainer import run_pgexplainer_workflow

        run_pgexplainer_workflow(
            cluster_profile=args.cluster_profile,
            feature_bank_root=args.feature_bank_root,
            model_cache_dir=args.model_cache_dir,
            output_root=args.output_root,
            submit=args.submit,
            batch_size=args.batch_size,
            runner=runner,
        )
        return 0
    try:
        if args.command == "mib":
            _run_mib(args, runner=runner)
            return 0
        command = build_delegated_command(args)
    except LogWorkflowError as exc:
        parser.error(str(exc))
    completed = runner(
        command,
        cwd=Path(__file__).resolve().parents[2],
        check=False,
    )
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
