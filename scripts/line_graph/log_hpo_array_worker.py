"""Run one task of the hyperparameter-search job array."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from config.line_graph_hpo import enumerate_line_graph_log_hpo_configs
from config.line_graph_log_study import LoadedLogStudyManifest, load_log_study_manifest
from mi.cluster import load_cluster_profile
from scripts.line_graph.launch_log_hpo import (
    LogHPOLaunchError,
    campaign_task_identity,
)


class LogHPOWorkerError(RuntimeError):
    """Raised when one LoG HPO task cannot run."""


def _load_source_checkout(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LogHPOWorkerError(f"Invalid source-checkout file: {path}") from exc
    if not isinstance(payload, dict):
        raise LogHPOWorkerError("Source-checkout file must contain one JSON object.")
    return payload


def _resolve_row(
    manifest: LoadedLogStudyManifest,
    global_row: int,
) -> tuple[object, int, dict[str, object]]:
    if global_row < 0 or global_row >= manifest.total_rows:
        raise LogHPOWorkerError("LoG row is outside the selected profile.")
    arm_index, selection_position = divmod(global_row, manifest.rows_per_arm)
    arm = manifest.promotion_eligible_arms[arm_index]
    config_idx = manifest.selected_config_indices(arm.grid)[selection_position]
    configs = enumerate_line_graph_log_hpo_configs(arm.name)
    if len(configs) != 96:
        raise LogHPOWorkerError("Canonical LoG grid no longer contains 96 rows.")
    return arm, config_idx, dict(configs[config_idx])


def _resolve_campaign_task(
    manifest: LoadedLogStudyManifest,
    *,
    global_row_offset: int,
    local_task_id: int,
) -> tuple[int, object, int, dict[str, object], int | None]:
    try:
        global_row, fold_index = campaign_task_identity(
            manifest,
            global_row_offset=global_row_offset,
            local_task_id=local_task_id,
        )
    except LogHPOLaunchError as exc:
        raise LogHPOWorkerError(str(exc)) from exc
    arm, config_idx, config = _resolve_row(manifest, global_row)
    return global_row, arm, config_idx, config, fold_index


def _grid_search_command(
    *,
    manifest: LoadedLogStudyManifest,
    run_root: Path,
    source_checkout_path: Path,
    arm: object,
    config_idx: int,
    fold_index: int | None,
    evaluation_max_context_edges_per_batch: int | None = None,
) -> list[str]:
    selection = arm.modular_selection.to_dict()
    command = [
        sys.executable,
        "-u",
        "-m",
        "scripts.line_graph.line_graph_grid_search",
        "--backend",
        arm.grid,
        "--output-dir",
        str(run_root / "hpo" / arm.name),
        "--source-checkout-json",
        str(source_checkout_path),
        "--search-profile",
        "full",
        "--log-study-arm-name",
        arm.name,
        "--log-hpo-profile",
        manifest.hpo_profile_name,
        "--config-idx",
        str(config_idx),
        "--seed",
        str(manifest.hpo_seeds[0]),
        "--device",
        "cuda:0",
        "--feature-source",
        "runtime",
        "--runtime-feature-device",
        "cuda:0",
        "--feature-creation",
        str(selection["feature_creation"]),
        "--feature-alignment",
        str(selection["feature_alignment"]),
        "--graph-transformation",
        str(selection["graph_transformation"]),
        "--graph-connectivity",
        str(selection["graph_connectivity"]),
        "--expected-seeds",
        "1",
        "--checkpoint-policy",
        "none",
        "--structural-split-spec",
        str(manifest.payload["split"]["path"]),
        "--no-prewarm-support-cache",
        "--require-curated-atb",
    ]
    if fold_index is not None:
        command.extend(["--fold-index", str(fold_index)])
    if evaluation_max_context_edges_per_batch is not None:
        command.extend(
            [
                "--evaluation-max-context-edges-per-batch",
                str(evaluation_max_context_edges_per_batch),
            ]
        )
    return command


def _validate_job_environment(repo_root: Path) -> None:
    if os.environ.get("MI_CLUSTER_ROLE") != "hpo_gpu":
        raise LogHPOWorkerError("LoG HPO tasks require the hpo_gpu role.")
    if not os.environ.get("SLURM_ARRAY_TASK_ID", "").strip():
        raise LogHPOWorkerError("LoG HPO tasks require a SLURM array allocation.")
    profile_path = os.environ.get("MI_CLUSTER_PROFILE", "").strip()
    if not profile_path:
        raise LogHPOWorkerError("LoG HPO task lacks its cluster profile.")
    profile = load_cluster_profile(profile_path, repository_root=repo_root)
    profile.validate_job_environment()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hpo-profile", required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--source-checkout-json", type=Path, required=True)
    parser.add_argument("--global-row-offset", type=int, required=True)
    parser.add_argument(
        "--evaluation-max-context-edges-per-batch",
        type=int,
        default=None,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo_root = Path(__file__).resolve().parents[2]
    _validate_job_environment(repo_root)
    manifest = load_log_study_manifest(hpo_profile=args.hpo_profile)
    source_checkout = _load_source_checkout(args.source_checkout_json)
    if not isinstance(source_checkout.get("git"), Mapping):
        raise LogHPOWorkerError("Source-checkout record lacks Git provenance.")
    _, arm, config_idx, _, fold_index = _resolve_campaign_task(
        manifest,
        global_row_offset=args.global_row_offset,
        local_task_id=int(os.environ["SLURM_ARRAY_TASK_ID"]),
    )
    subprocess.run(
        _grid_search_command(
            manifest=manifest,
            run_root=args.run_root,
            source_checkout_path=args.source_checkout_json,
            arm=arm,
            config_idx=config_idx,
            fold_index=fold_index,
            evaluation_max_context_edges_per_batch=(
                args.evaluation_max_context_edges_per_batch
            ),
        ),
        check=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
