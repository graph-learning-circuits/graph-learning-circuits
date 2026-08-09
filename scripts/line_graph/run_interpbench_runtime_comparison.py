"""Measure InterpBench inference cost, one method on one case at a time.

Each measurement runs in a fresh process, so a cell's cost is not affected by what ran before it.

The subcommands run in this order:
  initialize-log       build untrained models for the configurations to time
  plan                 list the method-by-case cells
  validate-log-inputs  check the feature bank covers those cells
  run-cell             time one cell, as a warm prime plus five cold and five warm runs
  collect              combine the observations into one result

observe takes a single observation and is what run-cell invokes per repetition.
workflow runs the whole sequence against a cluster profile.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Callable, Mapping, Sequence

from mi.cluster import load_cluster_profile
from mi.evaluation.interpbench_runtime_comparison import (
    build_initialized_log_checkpoints,
    build_runtime_comparison_plan,
    collect_runtime_observations,
    execute_runtime_observation,
    expected_observation_keys,
    load_initialized_log_checkpoints,
    load_trained_log_inventory,
    validate_log_runtime_inputs,
)
from mi.evaluation.official_source_checkout import (
    build_official_source_checkout_provenance,
)
from mi.file_io import atomic_write_json
from mi.utils.paths import get_repo_root
from scripts.line_graph.utils import build_source_checkout_provenance


_STUDY_CACHE_ENVIRONMENT_VARIABLES = (
    "MI_CACHE_ROOT",
    "HF_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "HF_DATASETS_CACHE",
    "TRANSFORMERS_CACHE",
    "TORCH_HOME",
    "TORCH_EXTENSIONS_DIR",
    "TORCHINDUCTOR_CACHE_DIR",
    "TRITON_CACHE_DIR",
    "CUDA_CACHE_PATH",
    "WANDB_DIR",
    "XDG_CACHE_HOME",
)
_JOB_ID_RE = re.compile(r"^[0-9]+$")


def _load_json(path: str | Path, *, surface: str) -> dict[str, object]:
    resolved = Path(path).expanduser().resolve(strict=True)
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{surface} is not valid UTF-8 JSON.") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{surface} must be a JSON object.")
    return payload


def _load_plan(path: str | Path) -> dict[str, object]:
    plan = _load_json(path, surface="Runtime comparison plan")
    unsigned = {key: value for key, value in plan.items() if key != "plan_sha256"}
    from mi.evaluation.interpbench_runtime_comparison import stable_json_sha256

    if plan.get("plan_sha256") != stable_json_sha256(unsigned):
        raise ValueError("Runtime comparison plan digest is invalid.")
    return plan


def _observation_filename(
    *,
    cell_id: str,
    role: str,
    cache_regime: str,
    repetition_index: int,
) -> str:
    return (
        f"{cell_id}__{role}__{cache_regime}__"
        f"{repetition_index:02d}.json"
    )


def _parse_component_config_index(value: str) -> tuple[int, int]:
    """Parse one explicit ``ARM_INDEX=CONFIG_INDEX`` selection."""
    arm_text, separator, config_text = value.partition("=")
    if separator != "=" or not arm_text or not config_text:
        raise argparse.ArgumentTypeError(
            "Component config selection must use ARM_INDEX=CONFIG_INDEX."
        )
    try:
        arm_index = int(arm_text)
        config_index = int(config_text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Component arm and config indices must be integers."
        ) from error
    return arm_index, config_index


def _component_config_index_mapping(
    selections: Sequence[tuple[int, int]],
) -> dict[int, int]:
    mapping: dict[int, int] = {}
    for arm_index, config_index in selections:
        if arm_index in mapping:
            raise ValueError(
                f"Component arm index {arm_index} was selected more than once."
            )
        mapping[arm_index] = config_index
    return mapping


def _add_execution_arguments(
    parser: argparse.ArgumentParser,
    *,
    allow_array_task: bool = False,
) -> None:
    parser.add_argument(
        "--plan",
        required=True,
        help="Cell list written by the plan subcommand.",
    )
    _add_log_inventory_arguments(parser)
    cell = parser.add_mutually_exclusive_group(required=True)
    cell.add_argument("--cell-id", help="Cell from the plan to run, by ID.")
    if allow_array_task:
        cell.add_argument(
            "--task-offset",
            type=int,
            help="Cell from the plan to run, by position. Use this from a job array.",
        )
    parser.add_argument(
        "--feature-bank-root",
        help="Cached feature bank; required only for a learned-predictor cell.",
    )
    parser.add_argument(
        "--model-cache-dir",
        required=True,
        help="Directory holding the downloaded models.",
    )
    parser.add_argument(
        "--output-root",
        required=True,
        help="Directory to write timing observations into.",
    )
    parser.add_argument(
        "--eval-example-count",
        type=int,
        required=True,
        help="Prompts to score per case when timing a method.",
    )
    parser.add_argument(
        "--support-materialize-batch-size",
        type=int,
        required=True,
        help="Batch size for building the support features a timed run needs.",
    )


def _add_log_inventory_arguments(
    parser: argparse.ArgumentParser,
    *,
    required: bool = False,
) -> None:
    group = parser.add_mutually_exclusive_group(required=required)
    group.add_argument(
        "--checkpoint-manifest",
        help="Manifest of untrained models written by initialize-log.",
    )
    group.add_argument(
        "--trained-post-hpo-plan",
        help="Retraining plan whose first-seed checkpoints have finished.",
    )


def _load_log_inventory(args: argparse.Namespace) -> dict[str, object] | None:
    if args.checkpoint_manifest is not None:
        return load_initialized_log_checkpoints(args.checkpoint_manifest)
    if args.trained_post_hpo_plan is not None:
        return load_trained_log_inventory(args.trained_post_hpo_plan)
    return None


def build_parser() -> argparse.ArgumentParser:
    """Build the runtime-comparison CLI."""
    parser = argparse.ArgumentParser(
        description=textwrap.dedent(__doc__),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    initialize = subparsers.add_parser(
        "initialize-log",
        help="Build untrained models for the named configurations.",
    )
    initialize.add_argument(
        "--component-config-index",
        action="append",
        required=True,
        type=_parse_component_config_index,
        metavar="ARM_INDEX=CONFIG_INDEX",
        help="Config index for one arm; repeat for each arm.",
    )
    initialize.add_argument(
        "--output-root",
        required=True,
        help="Directory to write the untrained models and their manifest into.",
    )

    plan = subparsers.add_parser(
        "plan",
        help="List the method-by-case cells to measure.",
    )
    _add_log_inventory_arguments(plan)
    plan.add_argument(
        "--output",
        required=True,
        help="Path to write the cell list to.",
    )

    validate_inputs = subparsers.add_parser(
        "validate-log-inputs",
        help="Check that the held-out feature bank covers the planned cells.",
    )
    _add_log_inventory_arguments(validate_inputs, required=True)
    validate_inputs.add_argument(
        "--feature-bank-root",
        required=True,
        help="Root of the cached feature store to check.",
    )

    observe = subparsers.add_parser(
        "observe",
        help="Take one timing observation for one cell.",
    )
    _add_execution_arguments(observe)
    observe.add_argument(
        "--role",
        choices=("warm_prime", "measured"),
        required=True,
        help="Whether this run warms the caches or is the one being timed.",
    )
    observe.add_argument(
        "--cache-regime",
        choices=("cold", "warm"),
        required=True,
        help="Whether to time the method with the caches cleared or already warm.",
    )
    observe.add_argument(
        "--repetition-index",
        type=int,
        required=True,
        help="Which repetition this is, for the observation's filename.",
    )
    observe.add_argument(
        "--output",
        required=True,
        help="Path to write this observation to.",
    )

    run_cell = subparsers.add_parser(
        "run-cell",
        help=(
            "Run one warm prime plus five cold and five warm observations "
            "in fresh child processes."
        ),
    )
    _add_execution_arguments(run_cell, allow_array_task=True)
    run_cell.add_argument(
        "--observations-root",
        required=True,
        help="Directory to write this cell's observations into.",
    )
    run_cell.add_argument(
        "--cache-root",
        required=True,
        help="Cache directory to clear between cold runs.",
    )

    collect = subparsers.add_parser(
        "collect",
        help="Combine the observation directories into one result.",
    )
    collect.add_argument(
        "--plan",
        required=True,
        help="Cell list written by the plan subcommand.",
    )
    collect.add_argument(
        "--observations-root",
        action="append",
        required=True,
        help="Observation root; repeat for each submitted run.",
    )
    collect.add_argument(
        "--output",
        required=True,
        help="Path to write the combined result to.",
    )

    workflow = subparsers.add_parser(
        "workflow",
        help="Plan, validate, launch, and collect every cell against a cluster profile.",
    )
    workflow.add_argument(
        "--cluster-profile",
        required=True,
        help="Path to the cluster profile JSON.",
    )
    workflow.add_argument(
        "--trained-post-hpo-plan",
        required=True,
        help="Plan from the post-hpo stage, whose first-seed checkpoints have finished.",
    )
    workflow.add_argument(
        "--feature-bank-root",
        required=True,
        help="Root of the cached feature store to read.",
    )
    workflow.add_argument(
        "--model-cache-dir",
        required=True,
        help="Directory holding the downloaded models.",
    )
    workflow.add_argument(
        "--output-root",
        required=True,
        help="Directory to write timing observations into.",
    )
    workflow.add_argument(
        "--eval-example-count",
        type=int,
        required=True,
        help="Prompts to score per case when timing a method.",
    )
    workflow.add_argument(
        "--support-materialize-batch-size",
        type=int,
        required=True,
        help="Batch size for building the support features a timed run needs.",
    )
    workflow.add_argument(
        "--submit",
        action="store_true",
        help="Submit the jobs. Without it, print the plan and submit nothing.",
    )
    return parser


def _run_observe(args: argparse.Namespace) -> dict[str, object]:
    plan = _load_plan(args.plan)
    log_inventory = _load_log_inventory(args)
    repo_root = get_repo_root().resolve()
    source_checkout = build_official_source_checkout_provenance(
        repo_root,
        base_source_checkout=build_source_checkout_provenance,
    )
    git = source_checkout.get("git")
    if not isinstance(git, Mapping) or not isinstance(git.get("commit"), str):
        raise ValueError("Current source checkout lacks an exact Git commit.")
    payload = execute_runtime_observation(
        plan=plan,
        log_inventory=log_inventory,
        cell_id=args.cell_id,
        role=args.role,
        cache_regime=args.cache_regime,
        repetition_index=args.repetition_index,
        feature_bank_root=args.feature_bank_root,
        model_cache_dir=args.model_cache_dir,
        output_root=args.output_root,
        eval_example_count=args.eval_example_count,
        support_materialize_batch_size=args.support_materialize_batch_size,
        source_checkout=source_checkout,
        expected_repository_sha=str(git["commit"]),
    )
    output = Path(args.output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Runtime observation already exists: {output}.")
    atomic_write_json(output, payload, sort_keys=True)
    return payload


def _run_cell(args: argparse.Namespace) -> dict[str, object]:
    plan = _load_plan(args.plan)
    if args.cell_id is None:
        raw_array_index = os.environ.get("SLURM_ARRAY_TASK_ID", "")
        if (
            args.task_offset is None
            or args.task_offset < 0
            or not raw_array_index.isdigit()
        ):
            raise ValueError(
                "Array runtime execution requires a nonnegative task offset "
                "and SLURM_ARRAY_TASK_ID."
            )
        cell_index = args.task_offset + int(raw_array_index)
        raw_cells = plan.get("cells")
        if not isinstance(raw_cells, list) or not 0 <= cell_index < len(raw_cells):
            raise ValueError("Runtime array cell index is outside the plan.")
        raw_cell = raw_cells[cell_index]
        if not isinstance(raw_cell, Mapping) or not isinstance(
            raw_cell.get("cell_id"),
            str,
        ):
            raise ValueError("Runtime array cell is malformed.")
        cell_id = str(raw_cell["cell_id"])
    else:
        cell_id = str(args.cell_id)
    keys = [
        key
        for key in expected_observation_keys(plan)
        if key[0] == cell_id
    ]
    if len(keys) != 11:
        raise ValueError(
            f"Runtime plan does not contain one 11-observation cell {cell_id!r}."
        )
    raw_cells = plan.get("cells")
    if not isinstance(raw_cells, list):
        raise ValueError("Runtime plan cells are malformed.")
    matching_cells = [
        cell
        for cell in raw_cells
        if isinstance(cell, Mapping) and cell.get("cell_id") == cell_id
    ]
    if len(matching_cells) != 1:
        raise ValueError(
            f"Runtime plan does not contain one exact cell {cell_id!r}."
        )
    cell_family = matching_cells[0].get("family")
    if cell_family == "log" and args.feature_bank_root is None:
        raise ValueError(
            "A component LoG runtime cell requires --feature-bank-root."
        )
    if (
        cell_family == "log"
        and args.checkpoint_manifest is None
        and args.trained_post_hpo_plan is None
    ):
        raise ValueError(
            "A component LoG runtime cell requires one checkpoint inventory."
        )
    if cell_family not in {"official", "log"}:
        raise ValueError(
            f"Runtime cell {cell_id!r} has an invalid family."
        )
    observations_root = Path(args.observations_root).expanduser().resolve()
    cache_root = Path(args.cache_root).expanduser().resolve()
    observations_root.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)
    cell_cache_root = cache_root / cell_id
    if cell_cache_root.exists() or cell_cache_root.is_symlink():
        raise FileExistsError(
            f"Runtime cell cache namespace already exists: {cell_cache_root}."
        )
    cell_cache_root.mkdir()
    script_path = Path(__file__).resolve()
    completed: list[str] = []
    warm_prime_succeeded = False
    for cell_id, role, cache_regime, repetition_index in keys:
        output_path = observations_root / _observation_filename(
            cell_id=cell_id,
            role=role,
            cache_regime=cache_regime,
            repetition_index=repetition_index,
        )
        if output_path.exists():
            raise FileExistsError(
                f"Runtime observation already exists: {output_path}."
            )
        observation_output_root = (
            Path(args.output_root).expanduser().resolve()
            / cell_id
            / role
            / cache_regime
            / f"{repetition_index:02d}"
        )
        if cache_regime == "warm":
            child_cache = cell_cache_root / "warm"
            if role == "warm_prime":
                child_cache.mkdir()
            else:
                if not warm_prime_succeeded:
                    raise RuntimeError(
                        "Warm-cache measurement lacks a successful prime."
                    )
                if not child_cache.is_dir() or child_cache.is_symlink():
                    raise RuntimeError(
                        "Warm-cache prime namespace is unavailable."
                    )
        else:
            cold_cache_root = cell_cache_root / "cold"
            cold_cache_root.mkdir(exist_ok=True)
            child_cache = cold_cache_root / f"{repetition_index:02d}"
            child_cache.mkdir()
        environment = dict(os.environ)
        for variable in _STUDY_CACHE_ENVIRONMENT_VARIABLES:
            environment[variable] = str(child_cache)
        command = [
            sys.executable,
            str(script_path),
            "observe",
            "--plan",
            str(Path(args.plan).resolve()),
            "--cell-id",
            cell_id,
            "--model-cache-dir",
            str(Path(args.model_cache_dir).resolve()),
            "--output-root",
            str(observation_output_root),
            "--eval-example-count",
            str(args.eval_example_count),
            "--support-materialize-batch-size",
            str(args.support_materialize_batch_size),
            "--role",
            role,
            "--cache-regime",
            cache_regime,
            "--repetition-index",
            str(repetition_index),
            "--output",
            str(output_path),
        ]
        if cell_family == "log":
            assert args.feature_bank_root is not None
            command[7:7] = [
                "--feature-bank-root",
                str(Path(args.feature_bank_root).resolve()),
            ]
        if args.checkpoint_manifest is not None:
            command[5:5] = [
                "--checkpoint-manifest",
                str(Path(args.checkpoint_manifest).resolve()),
            ]
        elif args.trained_post_hpo_plan is not None:
            command[5:5] = [
                "--trained-post-hpo-plan",
                str(Path(args.trained_post_hpo_plan).resolve()),
            ]
        subprocess.run(command, check=True, env=environment)
        if not output_path.is_file():
            raise RuntimeError(
                "Runtime child did not write its expected successful observation."
            )
        observation = _load_json(
            output_path,
            surface=f"Runtime observation {output_path.name}",
        )
        if (
            observation.get("status") != "success"
            or observation.get("cell_id") != cell_id
            or observation.get("role") != role
            or observation.get("cache_regime") != cache_regime
            or observation.get("repetition_index") != repetition_index
        ):
            raise RuntimeError(
                "Runtime child did not write its expected successful observation."
            )
        if role == "warm_prime":
            warm_prime_succeeded = True
        completed.append(str(output_path))
    return {
        "cell_id": cell_id,
        "observation_count": len(completed),
        "observations": completed,
        "automatic_retries": 0,
    }


def _run_collect(args: argparse.Namespace) -> dict[str, object]:
    plan = _load_plan(args.plan)
    observations: list[dict[str, object]] = []
    for observations_root in args.observations_root:
        root = Path(observations_root).expanduser().resolve(strict=True)
        observations.extend(
            _load_json(path, surface=f"Runtime observation {path.name}")
            for path in sorted(root.glob("*.json"))
        )
    collection = collect_runtime_observations(
        plan=plan,
        observations=observations,
    )
    output = Path(args.output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Runtime collection already exists: {output}.")
    atomic_write_json(output, collection, sort_keys=True)
    return collection


def _runtime_worker_shell(module_args: Sequence[str]) -> str:
    command = shlex.join(
        [
            "-u",
            "-m",
            "scripts.line_graph.run_interpbench_runtime_comparison",
            *[str(argument) for argument in module_args],
        ]
    )
    return "\n".join(
        [
            "set -Eeuo pipefail",
            ': "${SLURM_JOB_ID:?A SLURM allocation is required.}"',
            'if [ "${SLURM_RESTART_COUNT:-0}" != "0" ]; then',
            '  echo "Restarted runtime jobs require manual review." >&2',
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
            '    echo "Cluster bootstrap script changed after submission." >&2',
            "    exit 2",
            "  fi",
            "fi",
            'source "${PROJECT_ROOT}/scripts/line_graph/log_hpo_environment.sh"',
            "configure_log_hpo_environment",
            f'exec "${{MI_CLUSTER_PYTHON_EXECUTABLE}}" {command}',
        ]
    )


def _build_runtime_sbatch_command(
    *,
    profile: object,
    role_name: str,
    phase: str,
    output_root: Path,
    module_args: Sequence[str],
    array_count: int | None = None,
    dependency_job_ids: Sequence[str] = (),
) -> list[str]:
    role = profile.role(role_name)
    expected_gpu_count = 1 if role_name == "heldout_eval_gpu" else 0
    if role.gpu_count != expected_gpu_count:
        raise ValueError(
            f"Runtime role {role_name!r} must request "
            f"{expected_gpu_count} GPU(s)."
        )
    if array_count is not None and (
        array_count <= 0 or array_count > role.array_chunk_size
    ):
        raise ValueError(
            "Runtime array size must be positive and no larger than the "
            "profile chunk."
        )
    dependencies = [str(job_id) for job_id in dependency_job_ids]
    if any(_JOB_ID_RE.fullmatch(job_id) is None for job_id in dependencies):
        raise ValueError("Runtime dependency job IDs must be decimal.")
    log_root = output_root / "slurm"
    launch_root = output_root / "launch"
    command = [
        "sbatch",
        "--parsable",
        "--no-requeue",
        "--nodes=1",
        "--ntasks=1",
        f"--chdir={get_repo_root().as_posix()}",
        f"--job-name=mi-runtime-{phase}",
        *role.scheduler_resource_argv(),
        profile.sbatch_export_argument(
            role_name=role_name,
            output_root=output_root.as_posix(),
            launch_state_root=launch_root.as_posix(),
        ),
    ]
    if dependencies:
        command.append(f"--dependency=afterok:{':'.join(dependencies)}")
    if array_count is None:
        command.extend(
            [
                f"--output={log_root.as_posix()}/{phase}_%j.out",
                f"--error={log_root.as_posix()}/{phase}_%j.err",
            ]
        )
    else:
        concurrency = min(array_count, role.max_parallel_tasks)
        command.extend(
            [
                f"--array=0-{array_count - 1}%{concurrency}",
                f"--output={log_root.as_posix()}/{phase}_%A_%a.out",
                f"--error={log_root.as_posix()}/{phase}_%A_%a.err",
            ]
        )
    command.append(f"--wrap={_runtime_worker_shell(module_args)}")
    return command


def _submit_runtime_command(
    command: Sequence[str],
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> str:
    completed = runner(
        list(command),
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or str(completed.returncode)
        raise RuntimeError(f"Runtime sbatch submission failed: {detail}")
    job_id = completed.stdout.strip().split(";", 1)[0]
    if _JOB_ID_RE.fullmatch(job_id) is None:
        raise RuntimeError(
            "Could not parse runtime job ID from sbatch --parsable output: "
            f"{completed.stdout!r}."
        )
    return job_id


def _runtime_array_commands(
    *,
    profile: object,
    plan_path: Path,
    trained_post_hpo_plan: Path,
    feature_bank_root: Path,
    model_cache_dir: Path,
    output_root: Path,
    cell_count: int,
    eval_example_count: int,
    support_materialize_batch_size: int,
    dependency_job_ids: Sequence[str] = (),
) -> list[list[str]]:
    role = profile.role("heldout_eval_gpu")
    commands: list[list[str]] = []
    for chunk_index, offset in enumerate(
        range(0, cell_count, role.array_chunk_size)
    ):
        count = min(role.array_chunk_size, cell_count - offset)
        commands.append(
            _build_runtime_sbatch_command(
                profile=profile,
                role_name="heldout_eval_gpu",
                phase=f"cells_{chunk_index:03d}",
                output_root=output_root,
                module_args=[
                    "run-cell",
                    "--plan",
                    plan_path.as_posix(),
                    "--trained-post-hpo-plan",
                    trained_post_hpo_plan.as_posix(),
                    "--task-offset",
                    str(offset),
                    "--feature-bank-root",
                    feature_bank_root.as_posix(),
                    "--model-cache-dir",
                    model_cache_dir.as_posix(),
                    "--output-root",
                    (output_root / "method-output").as_posix(),
                    "--eval-example-count",
                    str(eval_example_count),
                    "--support-materialize-batch-size",
                    str(support_materialize_batch_size),
                    "--observations-root",
                    (output_root / "observations").as_posix(),
                    "--cache-root",
                    (output_root / "cache").as_posix(),
                ],
                array_count=count,
                dependency_job_ids=dependency_job_ids,
            )
        )
    return commands


def _run_workflow(args: argparse.Namespace) -> dict[str, object]:
    if args.eval_example_count <= 0 or args.support_materialize_batch_size <= 0:
        raise ValueError("Runtime example and materialization counts must be positive.")
    repo_root = get_repo_root().resolve()
    profile = load_cluster_profile(
        args.cluster_profile,
        repository_root=repo_root,
    )
    output_root = Path(
        profile.resolve_persistent_path(
            args.output_root,
            context="Runtime output root",
        )
    )
    trained_post_hpo_plan = Path(
        args.trained_post_hpo_plan
    ).expanduser().resolve(strict=True)
    feature_bank_root = Path(args.feature_bank_root).expanduser().resolve(
        strict=True
    )
    model_cache_dir = Path(args.model_cache_dir).expanduser().resolve(
        strict=True
    )
    log_inventory = load_trained_log_inventory(trained_post_hpo_plan)
    plan = build_runtime_comparison_plan(log_inventory=log_inventory)
    output_root.mkdir(parents=True, exist_ok=True)
    for child in ("slurm", "launch", "observations", "cache", "method-output"):
        (output_root / child).mkdir(exist_ok=True)
    plan_path = output_root / "runtime-plan.json"
    if plan_path.exists():
        if _load_plan(plan_path) != plan:
            raise ValueError(
                "Existing runtime plan differs from the supplied inventory."
            )
    else:
        atomic_write_json(plan_path, plan, sort_keys=True)
    validation_command = _build_runtime_sbatch_command(
        profile=profile,
        role_name="merge_cpu",
        phase="validate",
        output_root=output_root,
        module_args=[
            "validate-log-inputs",
            "--trained-post-hpo-plan",
            trained_post_hpo_plan.as_posix(),
            "--feature-bank-root",
            feature_bank_root.as_posix(),
        ],
    )
    raw_cells = plan.get("cells")
    if not isinstance(raw_cells, list) or not raw_cells:
        raise ValueError("Runtime workflow plan contains no cells.")
    dry_run_arrays = _runtime_array_commands(
        profile=profile,
        plan_path=plan_path,
        trained_post_hpo_plan=trained_post_hpo_plan,
        feature_bank_root=feature_bank_root,
        model_cache_dir=model_cache_dir,
        output_root=output_root,
        cell_count=len(raw_cells),
        eval_example_count=args.eval_example_count,
        support_materialize_batch_size=args.support_materialize_batch_size,
    )
    collector_args = [
        "collect",
        "--plan",
        plan_path.as_posix(),
        "--observations-root",
        (output_root / "observations").as_posix(),
        "--output",
        (output_root / "runtime-collection.json").as_posix(),
    ]
    dry_run_collection = _build_runtime_sbatch_command(
        profile=profile,
        role_name="merge_cpu",
        phase="collect",
        output_root=output_root,
        module_args=collector_args,
    )
    result: dict[str, object] = {
        "submitted": False,
        "plan_path": str(plan_path),
        "plan_sha256": plan["plan_sha256"],
        "cell_count": len(raw_cells),
        "commands": {
            "validation": validation_command,
            "cell_arrays": dry_run_arrays,
            "collection": dry_run_collection,
        },
        "dependency_order": [
            "validation",
            "cell_arrays",
            "collection",
        ],
    }
    if not args.submit:
        return result
    validation_job_id = _submit_runtime_command(validation_command)
    array_commands = _runtime_array_commands(
        profile=profile,
        plan_path=plan_path,
        trained_post_hpo_plan=trained_post_hpo_plan,
        feature_bank_root=feature_bank_root,
        model_cache_dir=model_cache_dir,
        output_root=output_root,
        cell_count=len(raw_cells),
        eval_example_count=args.eval_example_count,
        support_materialize_batch_size=args.support_materialize_batch_size,
        dependency_job_ids=[validation_job_id],
    )
    array_job_ids = [
        _submit_runtime_command(command) for command in array_commands
    ]
    collection_command = _build_runtime_sbatch_command(
        profile=profile,
        role_name="merge_cpu",
        phase="collect",
        output_root=output_root,
        module_args=collector_args,
        dependency_job_ids=array_job_ids,
    )
    collection_job_id = _submit_runtime_command(collection_command)
    result.update(
        {
            "submitted": True,
            "commands": {
                "validation": validation_command,
                "cell_arrays": array_commands,
                "collection": collection_command,
            },
            "job_ids": {
                "validation": validation_job_id,
                "cell_arrays": array_job_ids,
                "collection": collection_job_id,
            },
        }
    )
    return result


def main(argv: Sequence[str] | None = None) -> dict[str, object]:
    """Execute one CLI command and return its JSON-compatible result."""
    args = build_parser().parse_args(argv)
    if args.command == "initialize-log":
        result = build_initialized_log_checkpoints(
            output_root=args.output_root,
            component_config_indices=_component_config_index_mapping(
                args.component_config_index
            ),
        )
    elif args.command == "plan":
        result = build_runtime_comparison_plan(
            log_inventory=_load_log_inventory(args),
        )
        output = Path(args.output).expanduser().resolve()
        if output.exists():
            raise FileExistsError(f"Runtime plan already exists: {output}.")
        atomic_write_json(output, result, sort_keys=True)
    elif args.command == "validate-log-inputs":
        result = validate_log_runtime_inputs(
            log_inventory=_load_log_inventory(args),
            feature_bank_root=args.feature_bank_root,
        )
    elif args.command == "observe":
        result = _run_observe(args)
    elif args.command == "run-cell":
        result = _run_cell(args)
    elif args.command == "collect":
        result = _run_collect(args)
    elif args.command == "workflow":
        result = _run_workflow(args)
    else:
        raise AssertionError(f"Unhandled command {args.command!r}.")
    if argv is None:
        print(json.dumps(result, indent=2, sort_keys=True))
    return result


if __name__ == "__main__":
    main()
