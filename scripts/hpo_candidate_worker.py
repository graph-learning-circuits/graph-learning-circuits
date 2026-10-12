#!/usr/bin/env python3
"""Run grouped cross-validation for one hyperparameter setting of a GCL configuration.

The script runs either every fold in one job or a single fold. With ``--merge``,
it combines the outputs of separate fold tasks. It writes the summary and the
last checkpoint of each fold to the result directory.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path

from config.graph_learning_hpo import (
    LINE_GRAPH_MAINTAINED_GROUPED_CV_EVAL_EVERY_STEPS,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_MAX_STEPS,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA,
    LINE_GRAPH_MAINTAINED_GROUPED_CV_PATIENCE_EVALS,
)
from config.study import (
    DEFAULT_STUDY_MANIFEST_PATH,
    HPO_PROFILE_NAMES,
    load_study_manifest,
)
from mi.file_io import atomic_write_json
from mi.utils.paths import get_data_dir, get_output_dir, get_result_dir
from mi.utils.structural_splits import (
    DEFAULT_STRUCTURAL_SPLIT_NAME,
    active_structural_split_name,
    check_structural_split_name,
    select_structural_split,
    structural_split_record_identity,
)
from scripts.graph_learning_hpo import (
    MEMORY_CHECK_EVAL_EVERY_STEPS,
    MEMORY_CHECK_MAX_STEPS,
    aggregate_line_graph_hpo_fold_results,
    line_graph_hpo_fold_result_path,
    line_graph_hpo_result_path,
    resolve_line_graph_hpo_case_resolution,
    run_line_graph_grid_point,
    validated_candidate_row,
)

SUMMARY_FILENAME = "summary.json"
FOLD_RECORD_FILENAME = "fold.json"
FOLD_OUTPUT_DIRNAME = "output"


class HPOWorkerError(RuntimeError):
    """Raised when a hyperparameter setting cannot run."""


def candidate_result_dir(result_root: Path, *, arm_name: str, config_idx: int) -> Path:
    """Return the result directory of one hyperparameter setting."""
    return result_root / str(arm_name) / f"c{int(config_idx):02d}"


def fold_shard_dir(
    result_root: Path, *, arm_name: str, config_idx: int, fold_index: int
) -> Path:
    """Return the result directory for one fold."""
    return (
        candidate_result_dir(result_root, arm_name=arm_name, config_idx=config_idx)
        / f"fold{int(fold_index)}"
    )


def _run_grid_candidate(
    manifest,
    arm,
    *,
    output_dir: Path,
    config_idx: int,
    seed: int,
    evaluation_max_context_edges_per_batch: int | None = None,
    memory_check: bool = False,
    max_steps: int | None = None,
    eval_every_steps: int | None = None,
    validation_score_export_step: int | None = None,
    fold_index: int | None = None,
) -> dict[str, object]:
    """Run grouped cross-validation for one hyperparameter setting and return the result."""
    if validation_score_export_step is not None:
        max_steps = validation_score_export_step
    elif max_steps is None:
        max_steps = (
            MEMORY_CHECK_MAX_STEPS
            if memory_check
            else LINE_GRAPH_MAINTAINED_GROUPED_CV_MAX_STEPS
        )
    if eval_every_steps is None:
        eval_every_steps = (
            MEMORY_CHECK_EVAL_EVERY_STEPS
            if memory_check
            else LINE_GRAPH_MAINTAINED_GROUPED_CV_EVAL_EVERY_STEPS
        )
    resolution = resolve_line_graph_hpo_case_resolution(
        "",
        train_case_ids=[],
        val_case_ids=[],
        feature_source="runtime",
        require_curated_additional_tracrbench=True,
        n_folds=manifest.fold_count,
    )
    payload = run_line_graph_grid_point(
        backend=arm.grid,
        study_arm_name=arm.name,
        hpo_profile=manifest.hpo_profile_name,
        output_dir=str(output_dir),
        config_idx=config_idx,
        seed=seed,
        feature_bank_root="",
        feature_source="runtime",
        runtime_feature_device="cuda:0",
        train_case_ids=resolution.train_case_ids,
        val_case_ids=resolution.val_case_ids,
        device="cuda:0",
        alignment_input_dim=None,
        modular_selection=arm.modular_selection,
        max_steps=max_steps,
        eval_every_steps=eval_every_steps,
        patience_evals=LINE_GRAPH_MAINTAINED_GROUPED_CV_PATIENCE_EVALS,
        early_stopping_min_delta=LINE_GRAPH_MAINTAINED_GROUPED_CV_MIN_DELTA,
        telemetry_every_steps=0,
        expected_seeds=1,
        fold_index=fold_index,
        memory_check=memory_check,
        validation_score_export_step=validation_score_export_step,
        evaluation_max_context_edges_per_batch=evaluation_max_context_edges_per_batch,
        precomputed_split_manifest=resolution.split_manifest,
        precomputed_full_case_bank_ids=resolution.full_case_bank_ids,
    )
    if "error" in payload:
        raise HPOWorkerError(payload["error"])
    return payload


def publish_fold_checkpoints(
    row: Mapping[str, object], *, fold_count: int, destination: Path
) -> list[dict[str, object]]:
    """Copy the last checkpoint of each fold to the result directory."""
    runs = row.get("runs")
    if not isinstance(runs, list) or len(runs) != 1:
        raise HPOWorkerError("Expected exactly one run for one seed.")
    checkpoints = runs[0].get("fold_terminal_checkpoints")
    if not isinstance(checkpoints, list) or len(checkpoints) != fold_count:
        raise HPOWorkerError(
            f"Expected exactly {fold_count} fold checkpoints, one per fold."
        )
    published: list[dict[str, object]] = []
    for checkpoint in checkpoints:
        if not isinstance(checkpoint, Mapping):
            raise HPOWorkerError("A fold checkpoint record must be an object.")
        fold_index = checkpoint.get("fold_index")
        if type(fold_index) is not int or not 0 <= fold_index < fold_count:
            raise HPOWorkerError("A fold checkpoint record has an invalid fold index.")
        source = Path(str(checkpoint.get("path", "")))
        if not source.is_file():
            raise HPOWorkerError(f"Fold {fold_index} has no saved checkpoint file.")
        relative_path = f"fold{fold_index}.pt"
        shutil.copyfile(source, destination / relative_path)
        published.append(
            {
                "fold_index": fold_index,
                "relative_path": relative_path,
                "terminal_step": checkpoint.get("terminal_step"),
                "terminal_metric": checkpoint.get("terminal_metric"),
            }
        )
    published.sort(key=lambda record: int(record["fold_index"]))
    if [record["fold_index"] for record in published] != list(range(fold_count)):
        raise HPOWorkerError("The copied checkpoints do not cover every fold.")
    return published


def publish_candidate_histories(
    row: Mapping[str, object], *, destination: Path
) -> dict[str, object]:
    """Copy the training histories and validation scores to the result directory."""
    run = row["runs"][0]
    artifacts = [("grouped_cv_metrics.json", run["metrics_path"])]
    folds = []
    for fold in run["fold_runs"]:
        fold_index = fold["fold_index"]
        relative_path = f"fold{fold_index}_metrics.json"
        artifacts.append((relative_path, fold["metrics_path"]))
        folds.append({"fold_index": fold_index, "relative_path": relative_path})
    for relative_path, source in artifacts:
        shutil.copyfile(source, destination / relative_path)
    score_source = grid_engine_output_dir() / "validation_scores"
    if not score_source.is_dir():
        raise HPOWorkerError(
            "The hyperparameter search wrote no validation_scores directory."
        )
    shutil.copytree(score_source, destination / "validation_scores", dirs_exist_ok=True)
    return {
        "grouped_metrics": "grouped_cv_metrics.json",
        "fold_metrics": folds,
        "validation_scores": "validation_scores",
    }


def _protocol_split_identity(payload: Mapping[str, object]) -> str:
    """Return the split_identity_sha256 recorded in a hyperparameter search result."""
    protocol = payload.get("protocol")
    identity = (
        protocol.get("split_identity_sha256") if isinstance(protocol, Mapping) else None
    )
    if not isinstance(identity, str) or not identity:
        raise HPOWorkerError(
            "The hyperparameter search result protocol is missing split_identity_sha256."
        )
    if identity != structural_split_record_identity(active_structural_split_name()):
        raise HPOWorkerError(
            "The hyperparameter search result does not match the SHA-256 identifier of the split record."
        )
    return identity


def _row_without_job_local_paths(row: Mapping[str, object]) -> dict[str, object]:
    """Return the summary row without paths into the scratch directory of the job."""
    published = dict(row)
    runs = []
    for run in published.get("runs", []):
        if not isinstance(run, Mapping):
            raise HPOWorkerError("A run record must be an object.")
        run_payload = {
            key: value
            for key, value in run.items()
            if key
            not in {
                "result_path",
                "metrics_path",
                "fold_metrics_paths",
                "fold_runs",
                "fold_terminal_checkpoints",
            }
        }
        runs.append(run_payload)
    published["runs"] = runs
    return published


def _resolve_candidate(
    *,
    manifest_path: str,
    hpo_profile: str | None,
    arm_name: str,
    config_idx: int,
    seed: int,
    split_name: str,
):
    """Select the split and return the study manifest and GCL configuration of one setting."""
    select_structural_split(split_name)
    resolved_manifest = Path(manifest_path).expanduser().resolve()
    if resolved_manifest != DEFAULT_STUDY_MANIFEST_PATH.resolve():
        raise HPOWorkerError(
            f"scripts.graph_learning_hpo reads {DEFAULT_STUDY_MANIFEST_PATH}, so it cannot run with {resolved_manifest}."
        )
    manifest = load_study_manifest(resolved_manifest, hpo_profile=hpo_profile)
    arm = manifest.arm(arm_name)
    if int(config_idx) not in manifest.selected_config_indices(arm.grid):
        raise HPOWorkerError(
            f"Hyperparameter setting {config_idx} is not part of the {manifest.hpo_profile_name} profile for backend {arm.grid!r}."
        )
    if int(seed) not in manifest.hpo_seeds:
        raise HPOWorkerError(
            f"Seed {seed} is not one of the hyperparameter search seeds."
        )
    return (manifest, arm)


def grid_engine_output_dir() -> Path:
    """Return the scratch directory where the hyperparameter search writes its outputs."""
    return get_output_dir() / "hpo"


def run_candidate(
    *,
    manifest_path: str,
    hpo_profile: str | None,
    arm_name: str,
    config_idx: int,
    seed: int,
    evaluation_max_context_edges_per_batch: int | None = None,
    memory_check: bool = False,
    max_steps: int | None = None,
    eval_every_steps: int | None = None,
    split_name: str = DEFAULT_STRUCTURAL_SPLIT_NAME,
) -> dict[str, object]:
    """Run all folds of one hyperparameter setting and write its summary to the result directory."""
    manifest, arm = _resolve_candidate(
        manifest_path=manifest_path,
        hpo_profile=hpo_profile,
        arm_name=arm_name,
        config_idx=config_idx,
        seed=seed,
        split_name=split_name,
    )
    output_dir = grid_engine_output_dir()
    _run_grid_candidate(
        manifest,
        arm,
        output_dir=output_dir,
        config_idx=config_idx,
        seed=seed,
        evaluation_max_context_edges_per_batch=evaluation_max_context_edges_per_batch,
        memory_check=memory_check,
        max_steps=max_steps,
        eval_every_steps=eval_every_steps,
    )
    return publish_candidate_summary(
        manifest=manifest,
        arm=arm,
        config_idx=config_idx,
        seed=seed,
        output_dir=output_dir,
        memory_check=memory_check,
    )


def publish_candidate_summary(
    *, manifest, arm, config_idx: int, seed: int, output_dir: Path, memory_check: bool
) -> dict[str, object]:
    """Write the summary, fold checkpoints, and training histories to the result directory."""
    result_path = line_graph_hpo_result_path(
        output_dir,
        arm.grid,
        int(config_idx),
        int(seed),
        search_profile="full",
    )
    if not result_path.is_file():
        raise HPOWorkerError(
            f"The hyperparameter search wrote no result at {result_path}."
        )
    row = validated_candidate_row(
        result_path,
        manifest=manifest,
        arm_name=arm.name,
        config_idx=int(config_idx),
        seed=int(seed),
    )
    destination = candidate_result_dir(
        get_result_dir(), arm_name=arm.name, config_idx=int(config_idx)
    )
    destination.mkdir(parents=True, exist_ok=True)
    published_checkpoints = publish_fold_checkpoints(
        row, fold_count=manifest.fold_count, destination=destination
    )
    histories = publish_candidate_histories(row, destination=destination)
    candidate_summary = {
        "schema_version": 1,
        "manifest_id": manifest.manifest_id,
        "hpo_profile": manifest.hpo_profile_name,
        "arm_name": arm.name,
        "backend": arm.grid,
        "operator": arm.operator,
        "modular_selection": arm.modular_selection.to_dict(),
        "config_idx": int(config_idx),
        "seed": int(seed),
        "fold_count": manifest.fold_count,
        "split_name": active_structural_split_name(),
        "split_identity_sha256": _protocol_split_identity(row),
        "memory_check": bool(memory_check),
        "selection_metric": row["protocol"]["selection_metric"],
        "row": _row_without_job_local_paths(row),
        "fold_terminal_checkpoints": published_checkpoints,
        "history_artifacts": histories,
    }
    atomic_write_json(destination / SUMMARY_FILENAME, candidate_summary)
    return candidate_summary


def run_fold_shard(
    *,
    manifest_path: str,
    hpo_profile: str | None,
    arm_name: str,
    config_idx: int,
    seed: int,
    fold_index: int,
    evaluation_max_context_edges_per_batch: int | None = None,
    validation_score_export_step: int | None = None,
    split_name: str = DEFAULT_STRUCTURAL_SPLIT_NAME,
) -> dict[str, object]:
    """Run one fold and write its output files and ``fold.json`` to the result directory."""
    manifest, arm = _resolve_candidate(
        manifest_path=manifest_path,
        hpo_profile=hpo_profile,
        arm_name=arm_name,
        config_idx=config_idx,
        seed=seed,
        split_name=split_name,
    )
    if not 0 <= int(fold_index) < manifest.fold_count:
        raise HPOWorkerError(
            f"Fold index {fold_index} is outside the range of {manifest.fold_count} folds."
        )
    output_dir = grid_engine_output_dir()
    _run_grid_candidate(
        manifest,
        arm,
        output_dir=output_dir,
        config_idx=config_idx,
        seed=seed,
        evaluation_max_context_edges_per_batch=evaluation_max_context_edges_per_batch,
        validation_score_export_step=validation_score_export_step,
        fold_index=int(fold_index),
    )
    fold_result_path = line_graph_hpo_fold_result_path(
        output_dir,
        arm.grid,
        int(config_idx),
        int(seed),
        int(fold_index),
        search_profile="full",
    )
    if not fold_result_path.is_file():
        raise HPOWorkerError(
            f"The hyperparameter search wrote no fold result at {fold_result_path}."
        )
    payload = json.loads(fold_result_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise HPOWorkerError(f"The fold result at {fold_result_path} is not an object.")
    if "error" in payload:
        raise HPOWorkerError(
            f"Fold {fold_index} of {arm.name} hyperparameter setting {config_idx} failed: {payload['error']}"
        )
    if int(payload.get("fold_index", -1)) != int(fold_index):
        raise HPOWorkerError(
            f"The fold result at {fold_result_path} is not fold {fold_index}."
        )
    fold_run = payload.get("fold_run")
    if not isinstance(fold_run, Mapping):
        raise HPOWorkerError("The fold result is missing fold_run.")
    run_dir = Path(str(fold_run.get("metrics_path", ""))).parent
    if not run_dir.is_dir():
        raise HPOWorkerError(f"The fold run directory {run_dir} does not exist.")
    files = [
        fold_result_path,
        *sorted(path for path in run_dir.rglob("*") if path.is_file()),
    ]
    score_dir = (
        output_dir
        / "validation_scores"
        / f"c{int(config_idx):02d}"
        / f"fold_{int(fold_index):02d}"
    )
    score_files = sorted(score_dir.glob("step_*.json"))
    if not score_files:
        raise HPOWorkerError("The fold wrote no validation scores.")
    for path in score_files:
        records = json.loads(path.read_text())
        if {record["case_id"] for record in records} != set(fold_run["val_case_ids"]):
            raise HPOWorkerError(
                "The fold validation scores do not cover every validation case."
            )
    files.extend(score_files)
    destination = fold_shard_dir(
        get_result_dir(),
        arm_name=arm.name,
        config_idx=int(config_idx),
        fold_index=int(fold_index),
    )
    relative_paths: list[str] = []
    for path in files:
        try:
            relative = path.resolve().relative_to(output_dir.resolve())
        except ValueError as exc:
            raise HPOWorkerError(
                f"Fold file {path} is outside the output directory {output_dir}."
            ) from exc
        target = destination / FOLD_OUTPUT_DIRNAME / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        relative_paths.append(relative.as_posix())
    record = {
        "schema_version": 1,
        "manifest_id": manifest.manifest_id,
        "hpo_profile": manifest.hpo_profile_name,
        "arm_name": arm.name,
        "backend": arm.grid,
        "config_idx": int(config_idx),
        "seed": int(seed),
        "fold_index": int(fold_index),
        "fold_count": manifest.fold_count,
        "split_name": active_structural_split_name(),
        "split_identity_sha256": _protocol_split_identity(payload),
        "best_metric": float(payload["best_metric"]),
        "best_step": int(payload["best_step"]),
        "output_dir": str(output_dir),
        "files": relative_paths,
    }
    if validation_score_export_step is not None:
        record["validation_score_export_step"] = int(validation_score_export_step)
    atomic_write_json(destination / FOLD_RECORD_FILENAME, record)
    return record


def load_fold_shards(
    root: Path,
    *,
    arm_name: str,
    config_idx: int,
    seed: int,
    fold_count: int,
    split_name: str = DEFAULT_STRUCTURAL_SPLIT_NAME,
) -> dict[int, tuple[Path, dict[str, object]]]:
    """Load the output of one fold task for each fold of one setting and split."""
    shards: dict[int, tuple[Path, dict[str, object]]] = {}
    split_name = check_structural_split_name(split_name)
    for record_path in sorted(Path(root).rglob(FOLD_RECORD_FILENAME)):
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if not isinstance(record, Mapping) or record.get("schema_version") != 1:
            raise HPOWorkerError(f"Unsupported fold record at {record_path}.")
        identity = (
            str(record["arm_name"]),
            int(record["config_idx"]),
            int(record["seed"]),
            record.get("split_name"),
        )
        if identity != (str(arm_name), int(config_idx), int(seed), str(split_name)):
            raise HPOWorkerError(
                f"Fold output at {record_path} belongs to GCL configuration {identity[0]!r}, hyperparameter setting {identity[1]}, seed {identity[2]}, split {identity[3]!r}, not to the setting being merged."
            )
        if record.get("split_identity_sha256") != structural_split_record_identity(
            split_name
        ):
            raise HPOWorkerError(
                f"Fold output at {record_path} does not match the SHA-256 identifier of the split record."
            )
        fold_index = int(record["fold_index"])
        if not 0 <= fold_index < int(fold_count):
            raise HPOWorkerError(
                f"Fold output at {record_path} names fold {fold_index}, which is out of range."
            )
        if fold_index in shards:
            raise HPOWorkerError(f"Two fold outputs describe fold {fold_index}.")
        shards[fold_index] = (record_path.parent, dict(record))
    missing = sorted(set(range(int(fold_count))) - set(shards))
    if missing:
        raise HPOWorkerError(
            f"Fold outputs are missing for folds {missing} of GCL configuration {arm_name!r}, hyperparameter setting {config_idx}. Every fold must finish before the merge."
        )
    return shards


def restore_fold_shards(
    shards: Mapping[int, tuple[Path, Mapping[str, object]]], *, output_dir: Path
) -> None:
    """Copy the fold outputs below ``output_dir`` and update the file paths they record."""
    output_dir = Path(output_dir).resolve()
    for fold_index in sorted(shards):
        shard_dir, record = shards[fold_index]
        recorded_root = Path(str(record["output_dir"])).resolve()
        inventory = {Path(relative) for relative in record["files"]}
        for relative in sorted(inventory):
            if relative.anchor or ".." in relative.parts:
                raise HPOWorkerError(f"Invalid fold file path: {relative}.")
            source = shard_dir / FOLD_OUTPUT_DIRNAME / relative
            if not source.is_file():
                raise HPOWorkerError(
                    f"Fold output {fold_index} is missing the file {relative}."
                )
            target = output_dir / relative
            if target.exists():
                raise HPOWorkerError(
                    f"Fold output {fold_index} would overwrite {target}, which another fold output already wrote."
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.suffix == ".json" and recorded_root != output_dir:
                payload = json.loads(source.read_text(encoding="utf-8"))
                changed = isinstance(
                    payload, Mapping
                ) and _relocate_artifact_references(
                    payload,
                    recorded_root=recorded_root,
                    output_dir=output_dir,
                    inventory=inventory,
                )
                if changed:
                    atomic_write_json(target, payload)
                else:
                    shutil.copyfile(source, target)
            else:
                shutil.copyfile(source, target)


def _relocate_artifact_references(
    payload: Mapping[str, object],
    *,
    recorded_root: Path,
    output_dir: Path,
    inventory: set[Path],
) -> bool:
    """Rewrite the file paths in a fold record to point below ``output_dir``.

    Return whether any path changed.
    """
    records = [payload]
    changed = False
    if isinstance(payload.get("fold_run"), dict):
        records.append(payload["fold_run"])
    for record in records:
        references = [
            (record, key) for key in ("result_path", "metrics_path", "checkpoint_path")
        ]
        checkpoint = record.get("terminal_checkpoint")
        if isinstance(checkpoint, dict):
            references.append((checkpoint, "path"))
        for container, key in references:
            value = container.get(key)
            if not value:
                continue
            try:
                relative = Path(value).resolve().relative_to(recorded_root)
            except ValueError as exc:
                raise HPOWorkerError(
                    f"File path is outside its recorded output directory: {value}."
                ) from exc
            if relative not in inventory:
                raise HPOWorkerError(
                    f"File path is absent from the fold output: {relative}."
                )
            if (
                key == "path"
                and "output_relative_path" in container
                and Path(container["output_relative_path"]) != relative
            ):
                raise HPOWorkerError(
                    "Checkpoint path disagrees with output_relative_path."
                )
            container[key] = str(output_dir / relative)
            changed = True
    return changed


def merge_candidate(
    *,
    manifest_path: str,
    hpo_profile: str | None,
    arm_name: str,
    config_idx: int,
    seed: int,
    fold_shards_root: Path | None = None,
    split_name: str = DEFAULT_STRUCTURAL_SPLIT_NAME,
) -> dict[str, object]:
    """Merge the fold outputs of one hyperparameter setting and write its summary."""
    manifest, arm = _resolve_candidate(
        manifest_path=manifest_path,
        hpo_profile=hpo_profile,
        arm_name=arm_name,
        config_idx=config_idx,
        seed=seed,
        split_name=split_name,
    )
    shards = load_fold_shards(
        fold_shards_root if fold_shards_root is not None else get_data_dir(),
        arm_name=arm.name,
        config_idx=int(config_idx),
        seed=int(seed),
        fold_count=manifest.fold_count,
        split_name=split_name,
    )
    output_dir = grid_engine_output_dir()
    restore_fold_shards(shards, output_dir=output_dir)
    payload = aggregate_line_graph_hpo_fold_results(
        backend=arm.grid,
        study_arm_name=arm.name,
        hpo_profile=manifest.hpo_profile_name,
        output_dir=str(output_dir),
        search_profile="full",
        config_idx=config_idx,
        seed=seed,
        modular_selection=arm.modular_selection,
        expected_seeds=1,
    )
    if "error" in payload:
        raise HPOWorkerError(payload["error"])
    return publish_candidate_summary(
        manifest=manifest,
        arm=arm,
        config_idx=config_idx,
        seed=seed,
        output_dir=output_dir,
        memory_check=False,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--manifest", default=str(DEFAULT_STUDY_MANIFEST_PATH))
    parser.add_argument("--study-arm-name", required=True)
    parser.add_argument("--hpo-profile", choices=HPO_PROFILE_NAMES, default=None)
    parser.add_argument("--config-idx", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--split",
        default=DEFAULT_STRUCTURAL_SPLIT_NAME,
        help="Name of the evaluation split.",
    )
    parser.add_argument(
        "--evaluation-max-context-edges-per-batch",
        type=int,
        default=None,
        help="Maximum number of edges per validation batch for DirGNN on the directed line graph.",
    )
    parser.add_argument(
        "--memory-check",
        action="store_true",
        help="Stop each fold after a short run to measure peak GPU memory. The summary is marked so that it cannot be used for selection.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum number of training steps for --memory-check.",
    )
    parser.add_argument(
        "--eval-every-steps",
        type=int,
        default=None,
        help="Number of steps between validations for --memory-check.",
    )
    parser.add_argument("--validation-score-export-step", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--fold-index",
        type=int,
        default=None,
        help="Run only this fold and write its output for a later --merge.",
    )
    mode.add_argument(
        "--merge",
        action="store_true",
        help="Merge the outputs of separate fold tasks into one summary.",
    )
    parser.add_argument(
        "--fold-shards-root",
        default="",
        help="Directory with the fold outputs for --merge (default MI_DATA_ROOT).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if (args.max_steps is not None or args.eval_every_steps is not None) and (
        not args.memory_check
    ):
        raise HPOWorkerError(
            "--max-steps and --eval-every-steps require --memory-check."
        )
    if args.memory_check and (args.fold_index is not None or args.merge):
        raise HPOWorkerError(
            "--memory-check runs every fold in one job and cannot be combined with --fold-index or --merge."
        )
    if args.validation_score_export_step is not None and args.fold_index is None:
        raise HPOWorkerError("--validation-score-export-step requires --fold-index.")
    if args.fold_index is not None:
        record = run_fold_shard(
            manifest_path=args.manifest,
            hpo_profile=args.hpo_profile,
            arm_name=args.study_arm_name,
            config_idx=args.config_idx,
            seed=args.seed,
            fold_index=args.fold_index,
            evaluation_max_context_edges_per_batch=args.evaluation_max_context_edges_per_batch,
            validation_score_export_step=args.validation_score_export_step,
            split_name=args.split,
        )
        print(
            f"fold configuration={record['arm_name']} config_idx={record['config_idx']} fold={record['fold_index']} split={record['split_name']} best_metric={record['best_metric']:.6f} best_step={record['best_step']}"
        )
        return 0
    if args.merge:
        summary = merge_candidate(
            manifest_path=args.manifest,
            hpo_profile=args.hpo_profile,
            arm_name=args.study_arm_name,
            config_idx=args.config_idx,
            seed=args.seed,
            fold_shards_root=Path(args.fold_shards_root)
            if args.fold_shards_root
            else None,
            split_name=args.split,
        )
    else:
        summary = run_candidate(
            manifest_path=args.manifest,
            hpo_profile=args.hpo_profile,
            arm_name=args.study_arm_name,
            config_idx=args.config_idx,
            seed=args.seed,
            evaluation_max_context_edges_per_batch=args.evaluation_max_context_edges_per_batch,
            memory_check=bool(args.memory_check),
            max_steps=args.max_steps,
            eval_every_steps=args.eval_every_steps,
            split_name=args.split,
        )
    row = summary["row"]
    print(
        f"setting configuration={summary['arm_name']} config_idx={summary['config_idx']} split={summary['split_name']} mean_best_metric={float(row['mean_best_metric']):.6f} selected_common_step={row.get('selected_common_step')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
