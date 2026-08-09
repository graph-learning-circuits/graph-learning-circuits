"""SLURM orchestration helpers for the line-graph workflows.

These run inside a submitted job, not on a login node: they block while polling SLURM.
"""

from __future__ import annotations

from pathlib import Path

from mi.cluster import wait_for_job
from mi.data.feature_bank import (
    INTERPBENCH_MAINTAINED_TRAIN_QUERY_SIZE,
    INTERPBENCH_MAINTAINED_TRAIN_SUPPORT_SIZE,
    INTERPBENCH_MAINTAINED_VAL_QUERY_SIZE,
    INTERPBENCH_MAINTAINED_VAL_SUPPORT_SIZE,
    INTERPBENCH_RAW_FEATURE_VERSION,
    canonicalize_feature_version,
)
from mi.data.feature_bank import FeatureBankLayout
from scripts.slurm_array import submit_slurm_array


INTERPBENCH_TRAIN_FEATURE_BANK_POOLS = (
    "train_support",
    "train_query",
    "train_behavior",
    "val_support",
    "val_query",
    "val_behavior",
)


def get_incomplete_interpbench_feature_bank_cases(
    output_dir: str,
    case_ids: list[str],
    pools: list[str] | tuple[str, ...] = INTERPBENCH_TRAIN_FEATURE_BANK_POOLS,
) -> list[tuple[str]]:
    """Return InterpBench cases missing any requested feature-bank pool."""
    from mi.data.feature_bank import FeatureBankPool, load_feature_bank_manifest

    requested_pools = tuple(FeatureBankPool(str(pool)) for pool in pools)
    layout = FeatureBankLayout(Path(output_dir))
    incomplete: list[tuple[str]] = []
    for case_id in case_ids:
        manifest_path = layout.manifest_path("interpbench", case_id)
        if not manifest_path.exists():
            incomplete.append((case_id,))
            continue
        try:
            manifest = load_feature_bank_manifest(layout, "interpbench", case_id)
        except Exception:
            incomplete.append((case_id,))
            continue
        if manifest.missing_pools(requested_pools):
            incomplete.append((case_id,))
    return incomplete


def submit_interpbench_feature_bank_phase(
    phase_name: str,
    output_dir: str,
    case_ids: list[str],
    pools: list[str] | tuple[str, ...] = INTERPBENCH_TRAIN_FEATURE_BANK_POOLS,
    *,
    device: str = "cuda:0",
    batch_size: int = 8,
    train_query_size: int = INTERPBENCH_MAINTAINED_TRAIN_QUERY_SIZE,
    val_query_size: int = INTERPBENCH_MAINTAINED_VAL_QUERY_SIZE,
    train_support_size: int = INTERPBENCH_MAINTAINED_TRAIN_SUPPORT_SIZE,
    val_support_size: int = INTERPBENCH_MAINTAINED_VAL_SUPPORT_SIZE,
    feature_version: str = INTERPBENCH_RAW_FEATURE_VERSION,
    time_limit: str | None = None,
    mem: str | None = None,
    dry_run: bool = False,
    dependency_job_ids: str | list[str] | None = None,
    qos: str | None = None,
    partition: str | None = None,
    max_parallel_tasks: int | None = None,
) -> tuple[str | None, int]:
    """Submit missing InterpBench raw-feature-bank cases as GPU array tasks."""
    feature_version = canonicalize_feature_version(feature_version)
    tasks = get_incomplete_interpbench_feature_bank_cases(
        output_dir,
        case_ids,
        pools=pools,
    )
    if not tasks:
        return None, 0

    extra_cli_flags = " ".join(
        [
            f"--device {device}",
            f"--batch-size {batch_size}",
            f"--train-query-size {train_query_size}",
            f"--val-query-size {val_query_size}",
            f"--train-support-size {train_support_size}",
            f"--val-support-size {val_support_size}",
            f"--feature-version {feature_version}",
        ]
    )
    return submit_slurm_array(
        output_dir=output_dir,
        tasks=tasks,
        field_names=["case_id"],
        phase=phase_name,
        extra_cli_flags=extra_cli_flags,
        time_limit=time_limit,
        dry_run=dry_run,
        dependency_job_ids=dependency_job_ids,
        qos=qos,
        partition=partition,
        gres="gpu:1",
        mem=mem,
        max_parallel_tasks=max_parallel_tasks,
        script_module="scripts.line_graph.precompute_interpbench_feature_bank",
    )


def run_interpbench_feature_bank_phase(
    phase_name: str,
    output_dir: str,
    case_ids: list[str],
    pools: list[str] | tuple[str, ...] = INTERPBENCH_TRAIN_FEATURE_BANK_POOLS,
    *,
    device: str = "cuda:0",
    batch_size: int = 8,
    train_query_size: int = INTERPBENCH_MAINTAINED_TRAIN_QUERY_SIZE,
    val_query_size: int = INTERPBENCH_MAINTAINED_VAL_QUERY_SIZE,
    train_support_size: int = INTERPBENCH_MAINTAINED_TRAIN_SUPPORT_SIZE,
    val_support_size: int = INTERPBENCH_MAINTAINED_VAL_SUPPORT_SIZE,
    feature_version: str = INTERPBENCH_RAW_FEATURE_VERSION,
    time_limit: str | None = None,
    mem: str | None = None,
    max_retries: int = 1,
    check_interval: int = 60,
    dependency_job_ids: str | list[str] | None = None,
    qos: str | None = None,
    partition: str | None = None,
    max_parallel_tasks: int | None = None,
) -> bool:
    """Submit missing InterpBench feature-bank cases and retry until complete."""
    feature_version = canonicalize_feature_version(feature_version)
    for _attempt in range(max_retries + 1):
        incomplete = get_incomplete_interpbench_feature_bank_cases(
            output_dir,
            case_ids,
            pools=pools,
        )
        if not incomplete:
            return True
        job_id, _n_tasks = submit_interpbench_feature_bank_phase(
            phase_name,
            output_dir,
            case_ids,
            pools=pools,
            device=device,
            batch_size=batch_size,
            train_query_size=train_query_size,
            val_query_size=val_query_size,
            train_support_size=train_support_size,
            val_support_size=val_support_size,
            feature_version=feature_version,
            time_limit=time_limit,
            mem=mem,
            dry_run=False,
            dependency_job_ids=dependency_job_ids,
            qos=qos,
            partition=partition,
            max_parallel_tasks=max_parallel_tasks,
        )
        if job_id is not None:
            wait_for_job(job_id, check_interval)
        if not get_incomplete_interpbench_feature_bank_cases(
            output_dir,
            case_ids,
            pools=pools,
        ):
            return True
    return False


__all__ = [
    "INTERPBENCH_TRAIN_FEATURE_BANK_POOLS",
    "get_incomplete_interpbench_feature_bank_cases",
    "run_interpbench_feature_bank_phase",
    "submit_interpbench_feature_bank_phase",
]
