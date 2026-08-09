"""SLURM array submission helpers, independent of any experiment's training code."""

from __future__ import annotations

import json
import shlex
from collections import defaultdict
from pathlib import Path
from typing import Callable, Sequence
from uuid import uuid4

from mi.cluster import format_sbatch, submit_sbatch


def _resolve_project_root() -> Path:
    """Resolve the repository root without requiring a live git checkout."""
    return Path(__file__).resolve().parents[1]


def submit_slurm_array(
    output_dir: str,
    tasks: Sequence[tuple],
    field_names: Sequence[str],
    phase: str,
    *,
    extra_cli_flags: str = "",
    extra_cli_args: Sequence[str] | None = None,
    time_limit: str | None = None,
    dry_run: bool = False,
    dependency_job_ids: str | Sequence[str] | None = None,
    dependency_type: str = "afterok",
    qos: str | None = None,
    partition: str | None = None,
    gres: str = "gpu:1",
    mem: str | None = None,
    cpus: str | None = None,
    max_parallel_tasks: int | None = None,
    script_module: str,
) -> tuple[str | None, int]:
    """Submit a generic SLURM array for tuple-valued tasks."""
    if extra_cli_flags and extra_cli_args:
        raise ValueError("Pass at most one of extra_cli_flags or extra_cli_args.")
    task_list = list(tasks)
    if not task_list:
        print(f"All {phase} tasks are already complete.")
        return None, 0

    output_path = Path(output_dir)
    sbatch_dir = output_path / "sbatch_scripts"
    sbatch_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_path / "slurm_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    mapping = {
        "tasks": {
            str(i): dict(zip(field_names, task, strict=False))
            for i, task in enumerate(task_list)
        },
        "total_tasks": len(task_list),
        "phase": phase,
    }
    mapping_path = output_path / f"{phase}_{uuid4().hex[:8]}_task_mapping.json"
    mapping_path.write_text(json.dumps(mapping, indent=2) + "\n")

    print_lines = "\n".join(f"print(task[{field_name!r}])" for field_name in field_names)
    shell_assignments = "\n".join(
        f"{field_name.upper()}=$(echo \"$TASK_INFO\" | sed -n '{idx + 1}p')"
        for idx, field_name in enumerate(field_names)
    )
    echo_parts = ", ".join(f"{field_name}=${field_name.upper()}" for field_name in field_names)
    cli_args = [
        f'    --{field_name.replace("_", "-")} "${field_name.upper()}"'
        for field_name in field_names
    ]
    cli_args.append(f'    --output-dir "{output_dir}"')
    cli_block = " \\\n".join(cli_args)
    extra = ""
    if extra_cli_args:
        extra = f" {shlex.join(list(extra_cli_args))}"
    elif extra_cli_flags:
        extra = f" {extra_cli_flags}"

    task_commands = f"""
# {phase}: {len(task_list)} tasks
ARRAY_TASK_INDEX=$SLURM_ARRAY_TASK_ID
MAPPING_FILE="{mapping_path}"

TASK_INFO=$(python3 -c "
import json
with open('$MAPPING_FILE') as f:
    mapping = json.load(f)
task = mapping['tasks']['$ARRAY_TASK_INDEX']
{print_lines}
")

{shell_assignments}

echo "{phase}: {echo_parts}"

python -m {script_module}{extra} \\
{cli_block}
"""

    dependency_line = ""
    if dependency_job_ids is not None:
        if isinstance(dependency_job_ids, str):
            dependency_ids = [dependency_job_ids]
        else:
            dependency_ids = [job_id for job_id in dependency_job_ids if job_id]
        if dependency_ids:
            normalized_dependency_type = str(dependency_type).strip()
            if normalized_dependency_type not in {"afterok", "afterany", "afternotok"}:
                raise ValueError(
                    "dependency_type must be one of afterok, afterany, or afternotok."
                )
            dependency_line = (
                f"#SBATCH --dependency={normalized_dependency_type}:{':'.join(dependency_ids)}"
            )

    array_spec = f"0-{len(task_list) - 1}"
    if max_parallel_tasks is not None:
        if int(max_parallel_tasks) <= 0:
            raise ValueError("max_parallel_tasks must be positive when provided.")
        array_spec = f"{array_spec}%{int(max_parallel_tasks)}"

    content = format_sbatch(
        job_name=f"mi_{phase}",
        log_dir=log_dir,
        log_prefix=phase,
        array_spec=array_spec,
        time_limit=time_limit,
        dependency_line=dependency_line,
        project_dir=str(_resolve_project_root()),
        task_commands=task_commands,
        qos=qos,
        partition=partition,
        gres=gres,
        mem=mem,
        cpus=cpus,
    )
    sbatch_path = sbatch_dir / f"{phase}.sbatch"
    sbatch_path.write_text(content)

    if dry_run:
        print(f"[DRY RUN] Would submit {len(task_list)} {phase} tasks")
        return None, len(task_list)

    job_id = submit_sbatch(sbatch_path, dry_run=False)
    print(f"Submitted {phase}: {len(task_list)} tasks, job {job_id}")
    return job_id, len(task_list)


def submit_task_buckets(
    output_dir: str,
    tasks: Sequence[tuple],
    *,
    field_names: Sequence[str],
    phase: str,
    gpu_count_resolver: Callable[[tuple], int],
    extra_cli_flags: str = "",
    extra_cli_args: Sequence[str] | None = None,
    time_limit: str | None = None,
    dry_run: bool = False,
    dependency_job_ids: Sequence[str] | None = None,
    dependency_type: str = "afterok",
    qos: str | None = None,
    partition: str | None = None,
    mem: str | None = None,
    cpus: str | None = None,
    max_parallel_tasks: int | None = None,
    script_module: str,
    gres_resolver: Callable[[int], str] | None = None,
) -> list[tuple[str | None, int]]:
    """Submit one array per GPU-count bucket for a conceptual phase."""
    grouped: dict[int, list[tuple]] = defaultdict(list)
    for task in tasks:
        grouped[int(gpu_count_resolver(task))].append(task)
    results: list[tuple[str | None, int]] = []
    resolve_gres = gres_resolver or (lambda gpu_count: f"gpu:{gpu_count}")
    for gpu_count, bucket in sorted(grouped.items()):
        bucket_phase = phase if len(grouped) == 1 else f"{phase}_g{gpu_count}"
        results.append(
            submit_slurm_array(
                output_dir,
                bucket,
                field_names,
                bucket_phase,
                extra_cli_flags=extra_cli_flags,
                extra_cli_args=extra_cli_args,
                time_limit=time_limit,
                dry_run=dry_run,
                dependency_job_ids=dependency_job_ids,
                dependency_type=dependency_type,
                qos=qos,
                partition=partition,
                gres=resolve_gres(gpu_count),
                mem=mem,
                cpus=cpus,
                max_parallel_tasks=max_parallel_tasks,
                script_module=script_module,
            )
        )
    return results


__all__ = [
    "submit_slurm_array",
    "submit_task_buckets",
]
