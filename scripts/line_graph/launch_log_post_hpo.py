#!/usr/bin/env python3
"""Plan and optionally submit LoG post-HPO work for finalized HPO arms."""

from __future__ import annotations

import argparse
import textwrap
import json
import os
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from mi.cluster.profile import load_cluster_profile
from scripts.line_graph.log_post_hpo_contract import (
    EXPECTED_POST_HPO_ARM_COUNT,
    build_plan,
    canonical_paper_16_case_ids,
    repo_root,
)


class LogPostHPOLaunchError(RuntimeError):
    """Raised when ordinary post-HPO planning or submission fails."""


# Placeholder partition names. Partitions are opaque site inputs supplied by the
# external cluster profile. Replace this set with the local partitions whose
# ordinary-QoS arrays are not concurrency-throttled before submitting.
_UNTHROTTLED_NORMAL_GPU_PARTITIONS = frozenset(
    {"gpu_highmem", "gpu_primary", "gpu_secondary"}
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=textwrap.dedent(__doc__),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    evidence = parser.add_mutually_exclusive_group(required=True)
    evidence.add_argument("--hpo-completion", default="")
    evidence.add_argument(
        "--hpo-summary",
        action="append",
        default=[],
        help=(
            "Path to a completed arm's summary.json. "
            "Repeat for each arm that has finished."
        ),
    )
    evidence.add_argument(
        "--hpo-packet",
        default="",
        help=(
            "Search launch packet, used with --hpo-selection in place of a "
            "completion record."
        ),
    )
    parser.add_argument(
        "--hpo-selection",
        action="append",
        default=[],
        metavar="ARM=CONFIG_IDX:SELECTED_COMMON_STEP",
        help=(
            "Name the configuration to retrain for one arm. "
            "Only the named folds are checked; this does not derive arm finality "
            "or winner ranking, so naming an arm asserts that it is finished. "
            "Repeat per arm; requires --hpo-packet and --hpo-profile."
        ),
    )
    parser.add_argument(
        "--hpo-profile",
        choices=("full", "screening"),
        default="",
    )
    parser.add_argument("--cluster-profile", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--runtime-feature-batch-size", type=int, default=8)
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Submit the retraining, evaluation, and merge jobs.",
    )
    return parser


def _write_plan(path: Path, payload: Mapping[str, object]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite post-HPO plan: {path}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(
                payload,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _job_id(stdout: str) -> str:
    first = stdout.strip().splitlines()[0] if stdout.strip() else ""
    job_id = first.split(";", 1)[0]
    if not job_id.isdigit():
        raise LogPostHPOLaunchError(
            f"Could not parse scheduler job ID from {stdout!r}."
        )
    return job_id


def _submit(
    argv: Sequence[str],
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]],
) -> str:
    completed = runner(
        list(argv),
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise LogPostHPOLaunchError(
            f"sbatch failed with exit code {completed.returncode}: "
            f"{completed.stderr.strip()}"
        )
    job_id = _job_id(completed.stdout)
    print(f"Submitted {argv[-1]} as job {job_id}.", flush=True)
    return job_id


def _role_argv(
    profile: Any,
    *,
    role_name: str,
) -> list[str]:
    role = profile.role(role_name)
    tokens = list(role.scheduler_resource_argv())
    filtered: list[str] = []
    skip_value = False
    for token in tokens:
        if skip_value:
            skip_value = False
            continue
        if token == "--time":
            skip_value = True
            continue
        if token.startswith("--time="):
            continue
        filtered.append(token)
    return filtered


def _export_argument(
    profile: Any,
    *,
    role_name: str,
    output_root: str,
) -> str:
    return profile.sbatch_export_argument(
        role_name=role_name,
        output_root=output_root,
        launch_state_root=output_root,
    )


def _array_argument(role: Any, *, task_count: int) -> str:
    partitions = {
        partition.strip()
        for partition in str(role.partition or "").split(",")
        if partition.strip()
    }
    array = f"--array=0-{task_count - 1}"
    if (
        role.qos == "normal"
        and partitions
        and partitions <= _UNTHROTTLED_NORMAL_GPU_PARTITIONS
    ):
        return array
    return f"{array}%{min(task_count, role.max_parallel_tasks)}"


def submit_plan(
    plan_path: Path,
    *,
    plan: Mapping[str, object],
    profile: Any,
    output_root: str,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, str]:
    """Submit one promotion array, one dependent evaluation array, and one merge."""
    rows = plan.get("rows")
    if not isinstance(rows, list) or not rows:
        raise LogPostHPOLaunchError("Post-HPO plan contains no scheduler rows.")
    task_count = len(rows)
    wrapper = repo_root() / "scripts" / "line_graph" / "run_log_post_hpo_phase.sbatch"
    logs = PurePosixPath(output_root) / "logs"
    base = [
        "sbatch",
        "--parsable",
        "--no-requeue",
        f"--chdir={repo_root().as_posix()}",
    ]
    promotion_role = profile.role("promotion_gpu")
    promotion_job = _submit(
        [
            *base,
            "--job-name=log-post-hpo-promote",
            f"--output={logs.as_posix()}/promotion-%A_%a.out",
            f"--error={logs.as_posix()}/promotion-%A_%a.err",
            *_role_argv(profile, role_name="promotion_gpu"),
            _export_argument(
                profile,
                role_name="promotion_gpu",
                output_root=output_root,
            ),
            _array_argument(promotion_role, task_count=task_count),
            wrapper.as_posix(),
            plan_path.as_posix(),
            "promotion",
        ],
        runner=runner,
    )
    evaluation_role = profile.role("heldout_eval_gpu")
    evaluation_job = _submit(
        [
            *base,
            "--job-name=log-post-hpo-evaluate",
            f"--output={logs.as_posix()}/evaluation-%A_%a.out",
            f"--error={logs.as_posix()}/evaluation-%A_%a.err",
            *_role_argv(profile, role_name="heldout_eval_gpu"),
            _export_argument(
                profile,
                role_name="heldout_eval_gpu",
                output_root=output_root,
            ),
            _array_argument(evaluation_role, task_count=task_count),
            f"--dependency=afterok:{promotion_job}",
            wrapper.as_posix(),
            plan_path.as_posix(),
            "evaluation",
        ],
        runner=runner,
    )
    merge_job = _submit(
        [
            *base,
            "--job-name=log-post-hpo-merge",
            f"--output={logs.as_posix()}/merge-%j.out",
            f"--error={logs.as_posix()}/merge-%j.err",
            *_role_argv(profile, role_name="merge_cpu"),
            _export_argument(
                profile,
                role_name="merge_cpu",
                output_root=output_root,
            ),
            f"--dependency=afterok:{evaluation_job}",
            wrapper.as_posix(),
            plan_path.as_posix(),
            "merge",
        ],
        runner=runner,
    )
    return {
        "promotion": promotion_job,
        "evaluation": evaluation_job,
        "merge": merge_job,
    }


def run(
    args: argparse.Namespace,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, object]:
    profile = load_cluster_profile(
        args.cluster_profile,
        repository_root=repo_root(),
    )
    output_root = str(args.output_root).rstrip("/")
    if not output_root:
        raise LogPostHPOLaunchError("Output root must be non-empty.")
    model_cache_root = (
        PurePosixPath(profile.storage.data_root)
        / "official_interpbench_models"
    )
    plan = build_plan(
        hpo_completion_path=args.hpo_completion or None,
        hpo_summary_paths=args.hpo_summary,
        hpo_packet_path=args.hpo_packet or None,
        hpo_selections=args.hpo_selection,
        hpo_profile=args.hpo_profile,
        output_root=output_root,
        python_executable=profile.environment.python_executable,
        model_cache_root=model_cache_root.as_posix(),
        runtime_feature_batch_size=args.runtime_feature_batch_size,
    )
    plan_path = Path(str(plan["plan_path"]))
    _write_plan(plan_path, plan)
    row_count = len(plan["rows"])
    arm_count = len(plan["science_identity"]["winners"])
    result: dict[str, object] = {
        "plan": str(plan_path),
        "hpo_profile": plan["science_identity"]["hpo_profile"],
        "arm_count": arm_count,
        "checkpoint_count": row_count,
        "evaluation_count": row_count * len(canonical_paper_16_case_ids()),
        "campaign_complete": arm_count == EXPECTED_POST_HPO_ARM_COUNT,
        "submitted": False,
    }
    if args.submit:
        result["jobs"] = submit_plan(
            plan_path,
            plan=plan,
            profile=profile,
            output_root=output_root,
            runner=runner,
        )
        result["submitted"] = True
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    print(json.dumps(run(args), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
