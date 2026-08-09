"""Launch and merge the hyperparameter search.

Without --submit this prints the scheduler plan and submits nothing.
With --submit it submits the GPU job arrays and the CPU merge job that depends on them.

The screening profile, which the reported results use, evaluates 18 configurations per model variant under grouped five-fold cross-validation, one scheduler task per fold.
The full profile evaluates 96 configurations under ten folds, one task per configuration.
"""

from __future__ import annotations

import argparse
import textwrap
import hashlib
import json
import os
import re
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath

from config.line_graph_log_study import (
    LOG_HPO_PROFILE_NAMES,
    LoadedLogStudyManifest,
    LogStudyArm,
    load_log_study_manifest,
)
from mi.cluster import load_cluster_profile
from mi.file_io import atomic_write_json
from mi.importance.modular_pipeline import GRAPH_LEARNING_DIRGNN
from scripts.line_graph.utils import (
    build_source_checkout_provenance,
    canonical_source_checkout_binding,
)


LOG_ARRAY_SCRIPT = "scripts/line_graph/run_log_hpo_array.sbatch"
LOG_MERGE_SCRIPT = "scripts/line_graph/run_log_hpo_merge.sbatch"
COMPONENT_DIRGNN_GCN_CAMPAIGN = "component_dirgnn_gcn"
LOG_HPO_CAMPAIGN_NAMES = (COMPONENT_DIRGNN_GCN_CAMPAIGN,)
COMPONENT_DIRGNN_GCN_ARM_NAMES = (
    "feature_attention_raw_line_dirgnn_gcn",
    "feature_attention_raw_line_dirgnn_no_edges_gcn",
    "feature_attention_raw_heterograph_dirgnn_gcn",
    "feature_attention_raw_heterograph_dirgnn_no_edges_gcn",
)
COMPONENT_DIRGNN_GCN_CONFIG_INDICES = (12, 44, 63, 65, 85, 90)
_RUN_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$")


class LogHPOLaunchError(ValueError):
    """Raised when a LoG HPO launch is invalid."""


def resolve_log_hpo_campaign(
    manifest: LoadedLogStudyManifest,
    campaign: str,
) -> tuple[tuple[LogStudyArm, ...], dict[str, tuple[int, ...]]]:
    """Resolve one named campaign without exposing arbitrary arm or row selection."""
    name = str(campaign).strip()
    if not name:
        arms = manifest.promotion_eligible_arms
        return arms, {
            arm.name: manifest.selected_config_indices(arm.grid) for arm in arms
        }
    if name != COMPONENT_DIRGNN_GCN_CAMPAIGN:
        raise LogHPOLaunchError(f"Unsupported LoG HPO campaign {name!r}.")
    arm_names = COMPONENT_DIRGNN_GCN_ARM_NAMES
    config_indices = COMPONENT_DIRGNN_GCN_CONFIG_INDICES
    grid = "dirgnn"
    operator = "dirgnn_gcn"
    expected_hpo_config: dict[str, object] = {"dirgnn_convolution": "gcn"}
    if manifest.hpo_profile_name != "screening":
        raise LogHPOLaunchError(f"The {name} campaign requires the screening profile.")
    try:
        arms = tuple(manifest.arm(arm_name) for arm_name in arm_names)
    except ValueError as exc:
        raise LogHPOLaunchError(f"The {name} arm catalog is incomplete.") from exc
    eligible_names = set(manifest.promotion_eligible_arm_names)
    selected_indices = set(manifest.selected_config_indices(grid))
    if (
        any(
            arm.name not in eligible_names
            or arm.grid != grid
            or arm.operator != operator
            or manifest.hpo_config(arm) != expected_hpo_config
            for arm in arms
        )
        or not set(config_indices).issubset(selected_indices)
    ):
        raise LogHPOLaunchError(f"The {name} campaign differs from its reviewed catalog.")
    return arms, {arm.name: config_indices for arm in arms}


def sha256_file(path: Path) -> str:
    """Return the SHA-256 of one file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def campaign_tasks_per_row(manifest: LoadedLogStudyManifest) -> int:
    """Return scheduler tasks per logical row for one named profile."""
    if manifest.hpo_profile_name == "full":
        return 1
    if manifest.hpo_profile_name == "screening":
        return manifest.fold_count
    raise LogHPOLaunchError(
        f"Unsupported LoG HPO profile {manifest.hpo_profile_name!r}."
    )


def campaign_task_count(
    row_count: int,
    manifest: LoadedLogStudyManifest,
) -> int:
    """Return scheduler tasks for a contiguous logical-row range."""
    if type(row_count) is not int or row_count <= 0:
        raise LogHPOLaunchError("LoG campaign row count must be positive.")
    return row_count * campaign_tasks_per_row(manifest)


def campaign_task_identity(
    manifest: LoadedLogStudyManifest,
    *,
    global_row_offset: int,
    local_task_id: int,
) -> tuple[int, int | None]:
    """Map one array task to its logical row and optional fold."""
    if global_row_offset < 0 or local_task_id < 0:
        raise LogHPOLaunchError("LoG campaign task identity is malformed.")
    tasks_per_row = campaign_tasks_per_row(manifest)
    local_row, fold_index = divmod(local_task_id, tasks_per_row)
    global_row = global_row_offset + local_row
    if global_row >= manifest.total_rows:
        raise LogHPOLaunchError("LoG campaign task is outside the selected profile.")
    return global_row, None if tasks_per_row == 1 else fold_index


def campaign_global_rows(
    manifest: LoadedLogStudyManifest,
    campaign: str,
) -> tuple[int, ...]:
    """Return the manifest-global rows selected by one named campaign."""
    arms, indices_by_arm = resolve_log_hpo_campaign(manifest, campaign)
    eligible_positions = {
        arm.name: position
        for position, arm in enumerate(manifest.promotion_eligible_arms)
    }
    rows: list[int] = []
    for arm in arms:
        profile_indices = manifest.selected_config_indices(arm.grid)
        for config_idx in indices_by_arm[arm.name]:
            try:
                selection_position = profile_indices.index(config_idx)
            except ValueError as exc:
                raise LogHPOLaunchError(
                    f"Campaign config {config_idx} is absent for {arm.name}."
                ) from exc
            rows.append(
                eligible_positions[arm.name] * manifest.rows_per_arm
                + selection_position
            )
    if len(rows) != len(set(rows)):
        raise LogHPOLaunchError("LoG campaign rows are not unique.")
    return tuple(rows)


def deterministic_chunks(
    total_rows: int,
    rows_per_chunk: int,
) -> tuple[tuple[int, int], ...]:
    """Return ordered ``(global_offset, row_count)`` chunks."""
    if total_rows <= 0 or rows_per_chunk <= 0:
        raise LogHPOLaunchError("LoG row and chunk sizes must be positive.")
    return tuple(
        (offset, min(rows_per_chunk, total_rows - offset))
        for offset in range(0, total_rows, rows_per_chunk)
    )


def _require_run_id(value: str) -> str:
    run_id = str(value).strip()
    if _RUN_ID_RE.fullmatch(run_id) is None:
        raise LogHPOLaunchError(
            "--run-id must be a lowercase filesystem-safe identifier of at most "
            "128 characters."
        )
    return run_id


def _resolve_evaluation_context_edge_budget(value: object) -> int | None:
    """Resolve an optional positive execution-only component evaluation budget."""
    if value is None:
        return None
    if type(value) is not int:
        raise LogHPOLaunchError(
            "--evaluation-max-context-edges-per-batch must be a literal integer."
        )
    if value <= 0:
        raise LogHPOLaunchError(
            "--evaluation-max-context-edges-per-batch must be positive."
        )
    return value


def _require_clean_source_checkout(repo_root: Path) -> dict[str, object]:
    source = canonical_source_checkout_binding(
        build_source_checkout_provenance(repo_root)
    )
    git = source.get("git")
    if (
        not isinstance(git, Mapping)
        or git.get("available") is not True
        or git.get("dirty") is not False
        or re.fullmatch(r"[0-9a-f]{40}", str(git.get("commit", ""))) is None
    ):
        raise LogHPOLaunchError("LoG HPO requires a clean Git checkout.")
    return dict(source)


def _load_json_object(path: Path, *, surface: str) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LogHPOLaunchError(f"Invalid {surface}: {path}") from exc
    if not isinstance(payload, dict):
        raise LogHPOLaunchError(f"{surface} must be a JSON object.")
    return payload


def _write_new_json(path: Path, payload: Mapping[str, object]) -> None:
    if path.exists():
        raise LogHPOLaunchError(f"Refusing to overwrite existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, dict(payload))


def _runtime_environment_identity(profile: object) -> dict[str, object]:
    snapshot = profile.snapshot()
    payload = snapshot["payload"]
    assert isinstance(payload, Mapping)
    return {
        "environment": payload["environment"],
        "bootstrap_script": snapshot["bootstrap_script"],
        "storage": payload["storage"],
    }


def _run_paths(profile: object, run_id: str) -> tuple[Path, Path]:
    run_root = Path(
        profile.resolve_persistent_path(
            str(PurePosixPath(profile.storage.persistent_root) / run_id),
            context="LoG run root",
        )
    )
    return run_root, run_root / "source_checkout.json"


def build_array_commands(
    *,
    repo_root: Path,
    profile: object,
    manifest: LoadedLogStudyManifest,
    run_root: Path,
    source_checkout_path: Path,
    concurrency: int,
    campaign: str = "",
    evaluation_max_context_edges_per_batch: int | None = None,
) -> tuple[list[str], ...]:
    """Build the complete set of GPU array commands."""
    role = profile.role("hpo_gpu")
    evaluation_context_edge_budget = _resolve_evaluation_context_edge_budget(
        evaluation_max_context_edges_per_batch
    )
    if evaluation_context_edge_budget is not None:
        selected_arms, _ = resolve_log_hpo_campaign(manifest, campaign)
        if any(arm.grid != GRAPH_LEARNING_DIRGNN for arm in selected_arms):
            raise LogHPOLaunchError(
                "--evaluation-max-context-edges-per-batch requires an "
                "all-component DirGNN campaign."
            )
    if role.gpu_count != 1:
        raise LogHPOLaunchError("The hpo_gpu role must request exactly one GPU.")
    if concurrency <= 0 or concurrency > role.max_parallel_tasks:
        raise LogHPOLaunchError(
            f"Requested concurrency {concurrency} exceeds the profile ceiling "
            f"{role.max_parallel_tasks}."
        )
    tasks_per_row = campaign_tasks_per_row(manifest)
    rows_per_chunk = role.array_chunk_size // tasks_per_row
    if rows_per_chunk <= 0:
        raise LogHPOLaunchError(
            "The hpo_gpu array capacity cannot hold one complete HPO row."
        )
    log_root = run_root / "slurm" / "hpo"
    launch_root = run_root / "launch"
    commands: list[list[str]] = []
    selected_rows = campaign_global_rows(manifest, campaign)
    row_chunks = tuple(
        selected_rows[offset : offset + rows_per_chunk]
        for offset in range(0, len(selected_rows), rows_per_chunk)
    )
    for chunk_index, rows in enumerate(row_chunks):
        row_count = len(rows)
        task_count = campaign_task_count(row_count, manifest)
        if campaign:
            task_ranges = tuple(
                (
                    row * tasks_per_row,
                    (row + 1) * tasks_per_row - 1,
                )
                for row in rows
            )
            array_tasks = ",".join(
                str(start) if start == end else f"{start}-{end}"
                for start, end in task_ranges
            )
            global_offset = 0
        else:
            global_offset = rows[0]
            array_tasks = f"0-{task_count - 1}"
        command = [
            "sbatch",
            "--parsable",
            "--no-requeue",
            "--nodes=1",
            "--ntasks=1",
            f"--chdir={repo_root.as_posix()}",
            f"--job-name=mi-log-hpo-{_require_run_id(run_root.name)[:32]}-{chunk_index}",
            *role.scheduler_resource_argv(),
            profile.sbatch_export_argument(
                role_name="hpo_gpu",
                output_root=str(run_root),
                launch_state_root=str(launch_root),
            ),
            (
                f"--array={array_tasks}"
                if concurrency >= task_count
                else f"--array={array_tasks}%{concurrency}"
            ),
            f"--output={log_root.as_posix()}/%A_%a.out",
            f"--error={log_root.as_posix()}/%A_%a.err",
            LOG_ARRAY_SCRIPT,
            manifest.hpo_profile_name,
            run_root.as_posix(),
            source_checkout_path.as_posix(),
            str(global_offset),
        ]
        if evaluation_context_edge_budget is not None:
            command.append(str(evaluation_context_edge_budget))
        commands.append(command)
    return tuple(commands)


def build_merge_command(
    *,
    repo_root: Path,
    profile: object,
    manifest: LoadedLogStudyManifest,
    run_root: Path,
    source_checkout_path: Path,
    array_job_ids: Sequence[str],
    campaign: str = "",
) -> list[str]:
    """Build the CPU merge command dependent on all GPU arrays."""
    if not array_job_ids or any(
        re.fullmatch(r"[0-9]+", job_id) is None for job_id in array_job_ids
    ):
        raise LogHPOLaunchError("LoG merge dependencies are malformed.")
    role = profile.role("merge_cpu")
    if role.gpu_count != 0:
        raise LogHPOLaunchError("The merge_cpu role must not request a GPU.")
    log_root = run_root / "slurm" / "merge"
    command = [
        "sbatch",
        "--parsable",
        "--no-requeue",
        "--nodes=1",
        "--ntasks=1",
        f"--chdir={repo_root.as_posix()}",
        f"--job-name=mi-log-hpo-merge-{_require_run_id(run_root.name)[:32]}",
        f"--dependency=afterany:{':'.join(array_job_ids)}",
        *role.scheduler_resource_argv(),
        profile.sbatch_export_argument(
            role_name="merge_cpu",
            output_root=str(run_root),
            launch_state_root=str(run_root / "launch"),
        ),
        f"--output={log_root.as_posix()}/%j.out",
        f"--error={log_root.as_posix()}/%j.err",
        LOG_MERGE_SCRIPT,
        manifest.hpo_profile_name,
        run_root.as_posix(),
        source_checkout_path.as_posix(),
    ]
    if campaign:
        command.append(campaign)
    return command


def _submit(command: Sequence[str]) -> str:
    completed = subprocess.run(
        list(command),
        check=True,
        capture_output=True,
        text=True,
    )
    job_id = completed.stdout.strip().split(";", 1)[0]
    if re.fullmatch(r"[0-9]+", job_id) is None:
        raise LogHPOLaunchError(
            f"Unexpected sbatch --parsable output: {completed.stdout!r}"
        )
    return job_id


def _aggregate_screening_folds(
    *,
    run_root: Path,
    source_checkout: Mapping[str, object],
    manifest: LoadedLogStudyManifest,
    campaign: str = "",
) -> None:
    from scripts.line_graph.line_graph_grid_search import (
        aggregate_line_graph_hpo_fold_results,
    )

    arms, indices_by_arm = resolve_log_hpo_campaign(manifest, campaign)
    for arm in arms:
        arm_root = run_root / "hpo" / arm.name
        for config_idx in indices_by_arm[arm.name]:
            result = aggregate_line_graph_hpo_fold_results(
                backend=arm.grid,
                output_dir=str(arm_root),
                search_profile="full",
                config_idx=config_idx,
                seed=manifest.hpo_seeds[0],
                modular_selection=arm.modular_selection,
                expected_seeds=1,
                source_checkout=source_checkout,
                log_study_arm_name=arm.name,
                log_hpo_profile=manifest.hpo_profile_name,
            )
            if "error" not in result:
                continue
            successful_fold_count = result.get("successful_fold_count")
            failed_fold_count = result.get("failed_fold_count")
            failed_folds = result.get("failed_folds")
            if (
                result.get("config_state") != "failed"
                or result.get("missing_folds") != []
                or not isinstance(successful_fold_count, int)
                or not isinstance(failed_fold_count, int)
                or successful_fold_count + failed_fold_count != manifest.fold_count
                or failed_fold_count <= 0
                or not isinstance(failed_folds, list)
                or len(failed_folds) != failed_fold_count
            ):
                raise LogHPOLaunchError(str(result["error"]))


def _aggregate_winners(
    run_root: Path,
    manifest: LoadedLogStudyManifest,
    source_checkout: Mapping[str, object],
    campaign: str = "",
) -> list[dict[str, object]]:
    from scripts.line_graph.line_graph_grid_search import (
        aggregate_line_graph_grid,
        get_line_graph_hpo_paths,
    )

    arms, indices_by_arm = resolve_log_hpo_campaign(manifest, campaign)
    winners: list[dict[str, object]] = []
    for arm in arms:
        arm_root = run_root / "hpo" / arm.name
        expected_indices = indices_by_arm[arm.name]
        summary = aggregate_line_graph_grid(
            backend=arm.grid,
            output_dir=str(arm_root),
            search_profile="full",
            modular_selection=arm.modular_selection,
            expected_seeds=1,
            require_complete_seeds=True,
            log_study_arm_name=arm.name,
            expected_config_indices=expected_indices,
        )
        best = summary.get("best_config")
        results = summary.get("results")
        failed_configs = summary.get("failed_configs")
        successful_config_count = summary.get("successful_config_count")
        failed_config_count = summary.get("failed_config_count")
        incomplete_config_count = summary.get("incomplete_config_count")
        failed_config_indices = summary.get("failed_config_indices")
        failed_detail_indices = (
            [
                item.get("config_idx")
                for item in failed_configs
                if isinstance(item, Mapping)
            ]
            if isinstance(failed_configs, list)
            else []
        )
        if (
            not isinstance(best, Mapping)
            or not isinstance(results, list)
            or not isinstance(failed_configs, list)
            or not isinstance(successful_config_count, int)
            or not isinstance(failed_config_count, int)
            or not isinstance(failed_config_indices, list)
            or incomplete_config_count != 0
            or successful_config_count <= 0
            or successful_config_count + failed_config_count
            != len(expected_indices)
            or summary.get("campaign_is_complete") is not True
            or summary.get("selection_is_complete") is not True
            or len(results) != successful_config_count
            or len(failed_configs) != failed_config_count
            or failed_detail_indices != failed_config_indices
            or best.get("config_idx") not in expected_indices
            or best.get("config_idx") in failed_config_indices
        ):
            raise LogHPOLaunchError(
                f"Canonical per-arm aggregation is incomplete for {arm.name}."
            )
        for result in results:
            result_source = (
                result.get("source_checkout")
                if isinstance(result, Mapping)
                else None
            )
            if (
                not isinstance(result_source, Mapping)
                or dict(result_source) != dict(source_checkout)
            ):
                raise LogHPOLaunchError(
                    f"Canonical HPO result source differs from the launch source "
                    f"for {arm.name}."
                )
        selected_config = best.get("config")
        if not isinstance(selected_config, Mapping):
            raise LogHPOLaunchError(f"{arm.name} has no selected configuration.")
        paths = get_line_graph_hpo_paths(
            arm_root,
            arm.grid,
            search_profile="full",
            modular_selection=arm.modular_selection,
        )
        winners.append(
            {
                "arm_name": arm.name,
                "arm_sha256": arm.row_sha256,
                "backend": arm.grid,
                "config_idx": best["config_idx"],
                "selected_common_step": best["selected_common_step"],
                "mean_best_metric": best["mean_best_metric"],
                "config": dict(selected_config),
                "summary_path": str(paths["summary"]),
                "summary_file_sha256": sha256_file(paths["summary"]),
                "best_config_path": str(paths["best_config"]),
                "best_config_file_sha256": sha256_file(paths["best_config"]),
                "successful_config_count": successful_config_count,
                "failed_config_count": failed_config_count,
                "failed_configs": failed_configs,
            }
        )
    if [winner["arm_name"] for winner in winners] != [
        arm.name for arm in arms
    ]:
        raise LogHPOLaunchError(
            "LoG winner derivation did not produce every selected campaign arm."
        )
    return winners


def merge_campaign(
    *,
    repo_root: Path,
    hpo_profile: str,
    run_root: Path,
    source_checkout_path: Path,
    campaign: str = "",
) -> Path:
    """Aggregate completed rows and write the compact campaign result."""
    if os.environ.get("MI_CLUSTER_ROLE") != "merge_cpu":
        raise LogHPOLaunchError("Campaign aggregation requires the merge_cpu role.")
    profile_path = os.environ.get("MI_CLUSTER_PROFILE", "").strip()
    if not profile_path:
        raise LogHPOLaunchError("Campaign aggregation lacks its cluster profile.")
    profile = load_cluster_profile(profile_path, repository_root=repo_root)
    profile.validate_job_environment()
    manifest = load_log_study_manifest(hpo_profile=hpo_profile)
    arms, indices_by_arm = resolve_log_hpo_campaign(manifest, campaign)
    row_count = sum(len(indices_by_arm[arm.name]) for arm in arms)
    source_checkout = _load_json_object(
        source_checkout_path,
        surface="source checkout",
    )
    live_source_checkout = _require_clean_source_checkout(repo_root)
    if source_checkout != live_source_checkout:
        raise LogHPOLaunchError(
            "Campaign merge checkout differs from the recorded launch source."
        )
    if manifest.hpo_profile_name == "screening":
        _aggregate_screening_folds(
            run_root=run_root,
            source_checkout=source_checkout,
            manifest=manifest,
            campaign=campaign,
        )
    winners = _aggregate_winners(
        run_root,
        manifest,
        source_checkout,
        campaign=campaign,
    )
    completion_path = run_root / "hpo_campaign.json"
    completion = {
        "schema_version": 1,
        "status": "passed",
        "science": {
            "source_checkout": source_checkout,
            "manifest": manifest.binding(),
            "freeze": manifest.freeze_binding(),
            "data_contract": manifest.resolved_data_contract(),
        },
        "runtime_environment_identity": _runtime_environment_identity(profile),
        "row_count": row_count,
        "fold_execution_count": row_count * manifest.fold_count,
        "selection_scope": "per_arm",
        "winner_count": len(winners),
        "successful_config_count": sum(
            int(winner["successful_config_count"]) for winner in winners
        ),
        "failed_config_count": sum(
            int(winner["failed_config_count"]) for winner in winners
        ),
        "winners": winners,
    }
    _write_new_json(completion_path, completion)
    return completion_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=textwrap.dedent(__doc__),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--hpo-profile",
        choices=LOG_HPO_PROFILE_NAMES,
        default="screening",
    )
    parser.add_argument(
        "--campaign",
        choices=LOG_HPO_CAMPAIGN_NAMES,
        default="",
    )
    parser.add_argument("--cluster-profile", default="")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument(
        "--evaluation-max-context-edges-per-batch",
        type=int,
        default=None,
        help=(
            "Cap the edges processed per batch during component DirGNN validation. "
            "Omit to evaluate without a cap."
        ),
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Submit the printed plan. Without this flag the command is read-only.",
    )
    parser.add_argument("--merge", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run-root", default="", help=argparse.SUPPRESS)
    parser.add_argument(
        "--source-checkout-json",
        default="",
        help=argparse.SUPPRESS,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo_root = Path(__file__).resolve().parents[2]
    if args.merge:
        if not args.run_root or not args.source_checkout_json:
            raise LogHPOLaunchError("Internal merge arguments are incomplete.")
        completion = merge_campaign(
            repo_root=repo_root,
            hpo_profile=args.hpo_profile,
            run_root=Path(args.run_root),
            source_checkout_path=Path(args.source_checkout_json),
            campaign=args.campaign,
        )
        print(completion)
        return 0

    if not args.cluster_profile or not args.run_id:
        raise LogHPOLaunchError("--cluster-profile and --run-id are required.")
    run_id = _require_run_id(args.run_id)
    profile = load_cluster_profile(
        args.cluster_profile,
        repository_root=repo_root,
    )
    manifest = load_log_study_manifest(hpo_profile=args.hpo_profile)
    arms, indices_by_arm = resolve_log_hpo_campaign(manifest, args.campaign)
    evaluation_context_edge_budget = _resolve_evaluation_context_edge_budget(
        args.evaluation_max_context_edges_per_batch
    )
    row_count = sum(len(indices_by_arm[arm.name]) for arm in arms)
    selected_campaign_config_indices: tuple[int, ...] = ()
    if args.campaign:
        campaign_config_indices = {
            tuple(indices_by_arm[arm.name]) for arm in arms
        }
        if len(campaign_config_indices) != 1:
            raise LogHPOLaunchError(
                "A named LoG HPO campaign must select one shared config-index set."
            )
        selected_campaign_config_indices = next(iter(campaign_config_indices))
    run_root, source_checkout_path = _run_paths(profile, run_id)
    array_commands = build_array_commands(
        repo_root=repo_root,
        profile=profile,
        manifest=manifest,
        run_root=run_root,
        source_checkout_path=source_checkout_path,
        concurrency=args.concurrency,
        campaign=args.campaign,
        evaluation_max_context_edges_per_batch=evaluation_context_edge_budget,
    )
    plan = {
        "hpo_profile": manifest.hpo_profile_name,
        "rows_per_arm": (
            manifest.rows_per_arm
            if not args.campaign
            else len(selected_campaign_config_indices)
        ),
        "fold_count": manifest.fold_count,
        "arm_count": len(arms),
        "array_task_count": row_count * campaign_tasks_per_row(manifest),
        "fold_execution_count": row_count * manifest.fold_count,
        "run_root": str(run_root),
        "array_commands": [list(command) for command in array_commands],
    }
    if args.campaign:
        plan.update(
            {
                "campaign": args.campaign,
                "arm_names": [arm.name for arm in arms],
                "config_indices": list(selected_campaign_config_indices),
            }
        )
    if evaluation_context_edge_budget is not None:
        plan.update(
            {
                "evaluation_max_context_edges_per_batch_requested": (
                    evaluation_context_edge_budget
                ),
                "evaluation_max_context_edges_per_batch_effective": (
                    evaluation_context_edge_budget
                ),
            }
        )
    if not args.submit:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    source_checkout = _require_clean_source_checkout(repo_root)
    if run_root.exists():
        raise LogHPOLaunchError(
            f"Run root already exists; choose a fresh --run-id: {run_root}"
        )
    for path in (
        run_root / "slurm" / "hpo",
        run_root / "slurm" / "merge",
        run_root / "launch",
    ):
        path.mkdir(parents=True, exist_ok=True)
    _write_new_json(source_checkout_path, source_checkout)
    array_job_ids: list[str] = []
    try:
        for command in array_commands:
            array_job_ids.append(_submit(command))
    except Exception as exc:
        raise LogHPOLaunchError(
            f"GPU submission failed after accepted jobs {array_job_ids}."
        ) from exc
    merge_job_id = _submit(
        build_merge_command(
            repo_root=repo_root,
            profile=profile,
            manifest=manifest,
            run_root=run_root,
            source_checkout_path=source_checkout_path,
            array_job_ids=array_job_ids,
            campaign=args.campaign,
        )
    )
    print(
        json.dumps(
            {
                **plan,
                "array_job_ids": array_job_ids,
                "merge_job_id": merge_job_id,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
