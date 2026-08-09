#!/usr/bin/env python3
"""Plan, fit, select, and officially evaluate target-local PGExplainer."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shlex
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import torch

from mi.cluster import load_cluster_profile
from mi.evaluation.official_interpbench_evaluation import (
    OfficialInterpBenchEvaluationConfig,
    evaluate_official_interpbench_scores,
)
from mi.evaluation.official_interpbench_line_graph import (
    persist_raw_graph_artifact,
)
from mi.evaluation.official_source_checkout import (
    build_official_source_checkout_provenance,
)
from mi.file_io import atomic_write_json, sha256_file
from mi.graphs.raw_graph_artifact import raw_graph_artifact_hash
from mi.importance.pg_explainer.artifacts import (
    write_pg_checkpoint,
    write_pg_fit_result,
)
from mi.importance.pg_explainer.data import (
    build_edge_features,
    build_pg_training_batches,
    load_interpbench_pg_case,
)
from mi.importance.pg_explainer.evaluation import (
    build_official_interpbench_score_vector,
    evaluate_development_scores,
    pg_prediction_provenance,
)
from mi.importance.pg_explainer.study import (
    aggregate_hpo_results,
    build_hpo_plan,
    grid_point_from_plan,
    hpo_tasks,
    load_hpo_plan,
    paper_16_tasks,
    write_hpo_plan,
)
from mi.importance.pg_explainer.training import fit_target_local_pgexplainer
from mi.utils.paths import get_repo_root
from scripts.line_graph.utils import build_source_checkout_provenance


_HPO_PHASE = "pg_hpo"
_PAPER_16_PHASE = "pg_paper16"
_JOB_ID_RE = re.compile(r"^[0-9]+$")
_TRACR_SEQUENCE_MAP_WARNING = (
    "Creating a SequenceMap with both inputs being the same SOp is discouraged. "
    "You should use a Map instead."
)


class _KeepFirstTracrSequenceMapWarning(logging.Filter):
    def __init__(self) -> None:
        super().__init__()
        self._seen = False

    def filter(self, record: logging.LogRecord) -> bool:
        if (
            record.levelno != logging.WARNING
            or record.getMessage() != _TRACR_SEQUENCE_MAP_WARNING
        ):
            return True
        if self._seen:
            return False
        self._seen = True
        return True


def _install_tracr_sequence_map_warning_filter() -> None:
    logger = logging.getLogger("absl")
    if not any(
        isinstance(filter_, _KeepFirstTracrSequenceMapWarning)
        for filter_ in logger.filters
    ):
        logger.addFilter(_KeepFirstTracrSequenceMapWarning())


def _current_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=get_repo_root(),
        capture_output=True,
        text=True,
        check=True,
    )
    commit = result.stdout.strip().lower()
    if len(commit) != 40 or any(character not in "0123456789abcdef" for character in commit):
        raise ValueError("Could not resolve an exact Git commit for PG execution.")
    return commit


def _require_plan_source(plan: Mapping[str, object]) -> str:
    expected = str(plan.get("source_commit", "")).lower()
    observed = _current_commit()
    if expected != observed:
        raise ValueError(
            "PG execution checkout differs from the HPO plan: "
            f"expected={expected!r}, observed={observed!r}."
        )
    return observed


def _load_selection(path: Path | str) -> dict[str, object]:
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not load PG HPO selection {source}.") from exc
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != 1
        or payload.get("method") != "target_local_pgexplainer"
    ):
        raise ValueError("PG HPO selection has the wrong identity.")
    return payload


def _fit_one(args: argparse.Namespace) -> int:
    _install_tracr_sequence_map_warning_filter()
    plan = load_hpo_plan(args.plan)
    source_commit = _require_plan_source(plan)
    grid_point = grid_point_from_plan(plan, args.config_index)
    if args.study == "hpo":
        allowed_case_ids = {str(case_id) for case_id in plan["case_ids"]}
        if str(args.case_id) not in allowed_case_ids or int(args.seed) != 0:
            raise ValueError("HPO fit is outside the canonical 50-case, seed-0 study.")
    elif args.study == "paper_16":
        selection = _load_selection(args.selection)
        if (
            selection.get("source_commit") != source_commit
            or int(selection["selected_config_index"]) != int(args.config_index)
        ):
            raise ValueError("paper_16 fit does not use the selected global recipe.")
        if args.model_cache_dir is None:
            raise ValueError("paper_16 fit requires --model-cache-dir.")
    else:
        raise ValueError(f"Unsupported PG study {args.study!r}.")

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Target-local PG fits require one CUDA device.")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    case = load_interpbench_pg_case(
        str(args.case_id),
        device=str(device),
        batch_size=int(args.batch_size),
    )
    expected_edges = int(dict(plan["edge_counts"]).get(str(args.case_id), case.raw_graph.num_edges))
    if args.study == "hpo" and case.raw_graph.num_edges != expected_edges:
        raise ValueError(
            "Live canonical edge count differs from the development plan: "
            f"case={args.case_id} plan={expected_edges} live={case.raw_graph.num_edges}."
        )
    edge_features = build_edge_features(case.graph_data, device=device)
    batches = build_pg_training_batches(case)
    fit = fit_target_local_pgexplainer(
        edge_features=edge_features,
        batches=batches,
        config=grid_point.config,
        training_seed=int(args.seed),
    )
    raw_hash = raw_graph_artifact_hash(case.raw_graph)
    structure_hash = raw_graph_artifact_hash(
        replace(case.raw_graph, ground_truth_mask=None)
    )
    if args.study == "hpo":
        development_auroc, mean_density = evaluate_development_scores(
            fit.edge_scores,
            case.raw_graph,
        )
    else:
        development_auroc = None
        mean_density = float(fit.edge_scores.mean().item())

    checkpoint_path, checkpoint_sha256 = write_pg_checkpoint(
        output_dir=args.output_dir,
        study=args.study,
        case_id=str(args.case_id),
        grid_point=grid_point,
        fit=fit,
        raw_graph_hash=raw_hash,
        structure_hash=structure_hash,
        num_edges=case.raw_graph.num_edges,
        source_commit=source_commit,
    )

    extra_result_fields: dict[str, object] = {}
    if args.study == "paper_16":
        output_root = Path(args.output_dir)
        cell_name = (
            f"case_{args.case_id}_config_{int(args.config_index):02d}"
            f"_seed_{int(args.seed)}"
        )
        raw_graph_path = persist_raw_graph_artifact(
            case.raw_graph,
            output_root / "paper_16" / "raw_graphs" / f"{cell_name}.pt",
        )
        official_output_path = (
            output_root
            / "paper_16"
            / "official"
            / f"{cell_name}.json"
        )
        official_source = build_official_source_checkout_provenance(
            get_repo_root().resolve(),
            base_source_checkout=build_source_checkout_provenance,
        )
        git_identity = official_source.get("git")
        if not isinstance(git_identity, Mapping):
            raise ValueError("Official source provenance lacks Git identity.")
        prediction = pg_prediction_provenance(
            checkpoint_path=str(checkpoint_path),
            source_commit=source_commit,
            grid_point=grid_point,
            training_seed=int(args.seed),
            optimizer_example_count=case.optimizer_example_count,
            returned_example_count=case.returned_example_count,
        )
        score_vector = build_official_interpbench_score_vector(
            case_id=str(args.case_id),
            scores=fit.edge_scores,
            raw_graph=case.raw_graph,
            prediction_provenance=prediction,
        )
        evaluate_official_interpbench_scores(
            raw_graph=case.raw_graph,
            score_vector=score_vector,
            config=OfficialInterpBenchEvaluationConfig(
                output_path=official_output_path,
                raw_graph_path=raw_graph_path,
                model_cache_dir=Path(args.model_cache_dir),
                source_checkout=official_source,
                expected_repository_sha=str(git_identity["commit"]),
                device=str(device),
            ),
        )
        extra_result_fields = {
            "official_evaluation_path": str(official_output_path),
            "official_evaluation_sha256": sha256_file(official_output_path),
            "raw_graph_path": str(raw_graph_path),
            "raw_graph_file_sha256": sha256_file(raw_graph_path),
        }

    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    peak_memory = int(torch.cuda.max_memory_allocated(device))
    result_path, _ = write_pg_fit_result(
        output_dir=args.output_dir,
        study=args.study,
        case_id=str(args.case_id),
        grid_point=grid_point,
        training_seed=int(args.seed),
        development_auroc=development_auroc,
        mean_density=mean_density,
        raw_graph_hash=raw_hash,
        structure_hash=structure_hash,
        num_edges=case.raw_graph.num_edges,
        optimizer_example_count=case.optimizer_example_count,
        returned_example_count=case.returned_example_count,
        elapsed_seconds=elapsed,
        peak_cuda_memory_bytes=peak_memory,
        source_commit=source_commit,
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=checkpoint_sha256,
        extra_result_fields=extra_result_fields,
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "study": args.study,
                "case_id": str(args.case_id),
                "config_index": int(args.config_index),
                "seed": int(args.seed),
                "result_path": str(result_path),
                "elapsed_seconds": elapsed,
                "peak_cuda_memory_bytes": peak_memory,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


def _plan_hpo(args: argparse.Namespace) -> int:
    plan = build_hpo_plan(
        feature_bank_root=args.feature_bank_root,
        source_commit=_current_commit(),
    )
    write_hpo_plan(args.output, plan)
    print(json.dumps(plan, indent=2, sort_keys=True))
    return 0


def _aggregate_hpo(args: argparse.Namespace) -> int:
    if os.environ.get("MI_CLUSTER_PROFILE", "").strip():
        _validate_profile_job("merge_cpu")
    plan = load_hpo_plan(args.plan)
    _require_plan_source(plan)
    selection = aggregate_hpo_results(
        plan=plan,
        output_dir=args.output_dir,
    )
    atomic_write_json(
        args.output,
        selection,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )
    print(json.dumps(selection, indent=2, sort_keys=True))
    return 0


def _validate_profile_job(expected_role: str) -> object:
    if os.environ.get("MI_CLUSTER_ROLE") != expected_role:
        raise ValueError(
            f"PG job requires cluster role {expected_role!r}; "
            f"observed {os.environ.get('MI_CLUSTER_ROLE')!r}."
        )
    profile_path = os.environ.get("MI_CLUSTER_PROFILE", "").strip()
    if not profile_path:
        raise ValueError("PG job lacks its external cluster profile.")
    profile = load_cluster_profile(
        profile_path,
        repository_root=get_repo_root(),
    )
    output_root = os.environ.get("MI_OUTPUT_ROOT", "").strip()
    launch_state_root = os.environ.get("MI_LAUNCH_STATE_ROOT", "").strip()
    if not output_root or not launch_state_root:
        raise ValueError("PG job lacks its profile-bound output paths.")
    expected_exports = profile.environment_exports(
        role_name=expected_role,
        output_root=output_root,
        launch_state_root=launch_state_root,
    )
    mismatches = [
        name
        for name, expected in expected_exports.items()
        if os.environ.get(name) != expected
    ]
    if mismatches:
        raise ValueError(
            "PG job environment differs from its external cluster profile: "
            f"{', '.join(sorted(mismatches))}."
        )
    profile.validate_job_environment()
    return profile


def _worker_shell(module_args: Sequence[str]) -> str:
    command = shlex.join(
        [
            "-u",
            "-m",
            "scripts.line_graph.run_pg_explainer",
            *[str(argument) for argument in module_args],
        ]
    )
    return "\n".join(
        [
            "set -Eeuo pipefail",
            ': "${SLURM_JOB_ID:?A SLURM allocation is required.}"',
            'if [ "${SLURM_RESTART_COUNT:-0}" != "0" ]; then',
            '  echo "Restarted PG jobs require manual review." >&2',
            "  exit 2",
            "fi",
            'export PROJECT_ROOT="$(pwd -P)"',
            'if [ -n "${MI_CLUSTER_BOOTSTRAP_SCRIPT:-}" ]; then',
            '  observed_bootstrap_sha="$(',
            '    "${MI_CLUSTER_PYTHON_EXECUTABLE}" -c '
            "'import hashlib, pathlib, sys; "
            "print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' "
            '"${MI_CLUSTER_BOOTSTRAP_SCRIPT}"',
            "  )\"",
            '  if [ "${observed_bootstrap_sha}" != '
            '"${MI_CLUSTER_BOOTSTRAP_SHA256:-}" ]; then',
            '    echo "Cluster bootstrap script changed after PG submission." >&2',
            "    exit 2",
            "  fi",
            "fi",
            'source "${PROJECT_ROOT}/scripts/line_graph/log_hpo_environment.sh"',
            "configure_log_hpo_environment",
            f'exec "${{MI_CLUSTER_PYTHON_EXECUTABLE}}" {command}',
        ]
    )


def _build_sbatch_command(
    *,
    profile: object,
    role_name: str,
    phase: str,
    output_dir: Path,
    module_args: Sequence[str],
    array_count: int | None = None,
    dependency_job_ids: Sequence[str] = (),
) -> list[str]:
    role = profile.role(role_name)
    expected_gpu_count = 0 if role_name == "merge_cpu" else 1
    if role.gpu_count != expected_gpu_count:
        raise ValueError(
            f"PG role {role_name!r} must request {expected_gpu_count} GPU(s)."
        )
    if array_count is not None and (
        array_count <= 0 or array_count > role.array_chunk_size
    ):
        raise ValueError(
            "PG array size must be positive and no larger than the profile chunk."
        )
    dependencies = [str(job_id) for job_id in dependency_job_ids]
    if any(_JOB_ID_RE.fullmatch(job_id) is None for job_id in dependencies):
        raise ValueError("PG dependency job IDs must be decimal SLURM job IDs.")

    log_root = output_dir / "slurm"
    launch_root = output_dir / "launch"
    command = [
        "sbatch",
        "--parsable",
        "--no-requeue",
        "--nodes=1",
        "--ntasks=1",
        f"--chdir={get_repo_root().as_posix()}",
        f"--job-name=mi-{phase}",
        *role.scheduler_resource_argv(),
        profile.sbatch_export_argument(
            role_name=role_name,
            output_root=output_dir.as_posix(),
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
    command.append(f"--wrap={_worker_shell(module_args)}")
    return command


def _submit_command(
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
        raise RuntimeError(f"PG sbatch submission failed: {detail}")
    job_id = completed.stdout.strip().split(";", 1)[0]
    if _JOB_ID_RE.fullmatch(job_id) is None:
        raise RuntimeError(
            "Could not parse PG job ID from sbatch --parsable output: "
            f"{completed.stdout!r}."
        )
    return job_id


def _build_array_commands(
    *,
    profile: object,
    role_name: str,
    phase: str,
    study: str,
    task_count: int,
    plan_path: Path,
    output_dir: Path,
    selection_path: Path | None,
    model_cache_dir: Path | None,
    batch_size: int,
    dependency_job_ids: Sequence[str] = (),
) -> tuple[list[str], ...]:
    if task_count <= 0:
        raise ValueError("PG array task count must be positive.")
    role = profile.role(role_name)
    commands: list[list[str]] = []
    for chunk_index, offset in enumerate(
        range(0, task_count, role.array_chunk_size)
    ):
        count = min(role.array_chunk_size, task_count - offset)
        module_args = [
            "fit-array-cell",
            "--study",
            study,
            "--task-offset",
            str(offset),
            "--plan",
            plan_path.as_posix(),
            "--output-dir",
            output_dir.as_posix(),
            "--batch-size",
            str(int(batch_size)),
            "--device",
            "cuda:0",
        ]
        if selection_path is not None:
            module_args.extend(["--selection", selection_path.as_posix()])
        if model_cache_dir is not None:
            module_args.extend(["--model-cache-dir", model_cache_dir.as_posix()])
        commands.append(
            _build_sbatch_command(
                profile=profile,
                role_name=role_name,
                phase=f"{phase}_{chunk_index:03d}",
                output_dir=output_dir,
                module_args=module_args,
                array_count=count,
                dependency_job_ids=dependency_job_ids,
            )
        )
    return tuple(commands)


def _fit_array_cell(args: argparse.Namespace) -> int:
    role_name = "hpo_gpu" if args.study == "hpo" else "heldout_eval_gpu"
    _validate_profile_job(role_name)
    task_id = os.environ.get("SLURM_ARRAY_TASK_ID", "").strip()
    if not task_id.isdecimal():
        raise ValueError("PG array worker requires SLURM_ARRAY_TASK_ID.")
    plan = load_hpo_plan(args.plan)
    if args.study == "hpo":
        tasks = hpo_tasks(
            plan,
            output_dir=args.output_dir,
            include_completed=True,
        )
    else:
        if args.selection is None:
            raise ValueError("PG paper_16 array task requires its HPO selection.")
        selection = _load_selection(args.selection)
        tasks = paper_16_tasks(
            selected_config_index=int(selection["selected_config_index"]),
            output_dir=args.output_dir,
            include_completed=True,
        )
    task_index = int(args.task_offset) + int(task_id)
    if task_index < 0 or task_index >= len(tasks):
        raise ValueError(f"PG array task index {task_index} is out of range.")
    case_id, config_index, seed = tasks[task_index]

    return _fit_one(
        argparse.Namespace(
            study=args.study,
            plan=args.plan,
            selection=args.selection,
            case_id=str(case_id),
            config_index=int(config_index),
            seed=int(seed),
            output_dir=args.output_dir,
            model_cache_dir=args.model_cache_dir,
            batch_size=int(args.batch_size),
            device=args.device,
        )
    )


def run_pgexplainer_workflow(
    *,
    cluster_profile: Path | str | None,
    feature_bank_root: Path | str,
    model_cache_dir: Path | str,
    output_root: Path | str,
    submit: bool,
    batch_size: int = 32,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, object]:
    """Plan and optionally submit PG HPO, selection, and paper_16 evaluation."""
    profile = load_cluster_profile(
        cluster_profile,
        repository_root=get_repo_root(),
    )
    output_dir = Path(
        profile.resolve_persistent_path(
            str(output_root),
            context="PG output root",
        )
    )
    if submit and output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("PG workflow requires a new empty output root.")
    plan_path = output_dir / "hpo_plan.json"
    selection_path = output_dir / "hpo_selection.json"
    plan = build_hpo_plan(
        feature_bank_root=feature_bank_root,
        source_commit=_current_commit(),
    )
    if submit:
        (output_dir / "launch").mkdir(parents=True, exist_ok=True)
        (output_dir / "slurm").mkdir(parents=True, exist_ok=True)
        write_hpo_plan(plan_path, plan)
    hpo_task_count = len(
        hpo_tasks(plan, output_dir=output_dir, include_completed=True)
    )
    hpo_commands = _build_array_commands(
        profile=profile,
        role_name="hpo_gpu",
        phase=_HPO_PHASE,
        study="hpo",
        task_count=hpo_task_count,
        plan_path=plan_path,
        output_dir=output_dir,
        selection_path=None,
        model_cache_dir=None,
        batch_size=batch_size,
    )
    if not submit:
        result = {
            "cluster_profile": str(profile.path),
            "cluster_profile_sha256": profile.sha256,
            "hpo_array_count": len(hpo_commands),
            "hpo_commands": hpo_commands,
            "hpo_task_count": hpo_task_count,
            "output_root": output_dir.as_posix(),
            "paper_16_task_count": 80,
            "plan_path": plan_path.as_posix(),
            "selection_path": selection_path.as_posix(),
            "submitted": False,
        }
        print(json.dumps(result, indent=2, sort_keys=True))
        return result

    hpo_job_ids = [
        _submit_command(command, runner=runner)
        for command in hpo_commands
    ]
    aggregate_command = _build_sbatch_command(
        profile=profile,
        role_name="merge_cpu",
        phase="pg_hpo_select",
        output_dir=output_dir,
        module_args=(
            "aggregate-hpo",
            "--plan",
            plan_path.as_posix(),
            "--output-dir",
            output_dir.as_posix(),
            "--output",
            selection_path.as_posix(),
        ),
        dependency_job_ids=hpo_job_ids,
    )
    aggregate_job_id = _submit_command(aggregate_command, runner=runner)
    paper_task_count = len(
        paper_16_tasks(
            selected_config_index=0,
            output_dir=output_dir,
            include_completed=True,
        )
    )
    paper_commands = _build_array_commands(
        profile=profile,
        role_name="heldout_eval_gpu",
        phase=_PAPER_16_PHASE,
        study="paper_16",
        task_count=paper_task_count,
        plan_path=plan_path,
        output_dir=output_dir,
        selection_path=selection_path,
        model_cache_dir=Path(model_cache_dir),
        batch_size=batch_size,
        dependency_job_ids=(aggregate_job_id,),
    )
    paper_job_ids = [
        _submit_command(command, runner=runner)
        for command in paper_commands
    ]
    result = {
        "aggregate_job_id": aggregate_job_id,
        "cluster_profile": str(profile.path),
        "cluster_profile_sha256": profile.sha256,
        "hpo_job_ids": hpo_job_ids,
        "hpo_task_count": hpo_task_count,
        "output_root": output_dir.as_posix(),
        "paper_16_job_ids": paper_job_ids,
        "paper_16_task_count": paper_task_count,
        "plan_path": plan_path.as_posix(),
        "selection_path": selection_path.as_posix(),
        "submitted": True,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan = subparsers.add_parser("plan-hpo")
    plan.add_argument("--feature-bank-root", required=True)
    plan.add_argument("--output", required=True)
    plan.set_defaults(handler=_plan_hpo)

    fit = subparsers.add_parser("fit")
    fit.add_argument("--study", choices=("hpo", "paper_16"), required=True)
    fit.add_argument("--plan", required=True)
    fit.add_argument("--selection")
    fit.add_argument("--case-id", required=True)
    fit.add_argument("--config-index", required=True, type=int)
    fit.add_argument("--seed", required=True, type=int)
    fit.add_argument("--output-dir", required=True)
    fit.add_argument("--model-cache-dir")
    fit.add_argument("--batch-size", type=int, default=32)
    fit.add_argument("--device", default="cuda:0")
    fit.set_defaults(handler=_fit_one)

    array_fit = subparsers.add_parser("fit-array-cell")
    array_fit.add_argument("--study", choices=("hpo", "paper_16"), required=True)
    array_fit.add_argument("--task-offset", required=True, type=int)
    array_fit.add_argument("--plan", required=True)
    array_fit.add_argument("--selection")
    array_fit.add_argument("--output-dir", required=True)
    array_fit.add_argument("--model-cache-dir")
    array_fit.add_argument("--batch-size", type=int, default=32)
    array_fit.add_argument("--device", default="cuda:0")
    array_fit.set_defaults(handler=_fit_array_cell)

    aggregate = subparsers.add_parser("aggregate-hpo")
    aggregate.add_argument("--plan", required=True)
    aggregate.add_argument("--output-dir", required=True)
    aggregate.add_argument("--output", required=True)
    aggregate.set_defaults(handler=_aggregate_hpo)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
