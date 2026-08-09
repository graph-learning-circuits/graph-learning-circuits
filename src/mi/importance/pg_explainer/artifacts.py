"""Reproducible artifacts for target-local PGExplainer fits."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Mapping

import torch

from mi.data.feature_bank import atomic_torch_save
from mi.file_io import atomic_write_json, sha256_file
from mi.importance.pg_explainer.config import PGExplainerGridPoint
from mi.importance.pg_explainer.training import TargetLocalPGFit


PG_CHECKPOINT_SCHEMA_VERSION = 1
PG_RESULT_SCHEMA_VERSION = 1


def fit_artifact_paths(
    output_dir: Path | str,
    *,
    study: str,
    case_id: str,
    config_index: int,
    seed: int,
) -> tuple[Path, Path]:
    """Return the canonical checkpoint and result paths for one fit."""
    root = (
        Path(output_dir)
        / str(study)
        / f"case_{case_id}"
        / f"config_{int(config_index):02d}_seed_{int(seed)}"
    )
    return root.with_suffix(".pt"), root.with_suffix(".json")


def write_pg_checkpoint(
    *,
    output_dir: Path | str,
    study: str,
    case_id: str,
    grid_point: PGExplainerGridPoint,
    fit: TargetLocalPGFit,
    raw_graph_hash: str,
    structure_hash: str,
    num_edges: int,
    source_commit: str,
) -> tuple[Path, str]:
    """Write one complete trained scorer checkpoint."""
    checkpoint_path, _ = fit_artifact_paths(
        output_dir,
        study=study,
        case_id=case_id,
        config_index=grid_point.config_index,
        seed=fit.training_seed,
    )
    state_dict = {
        name: tensor.detach().cpu()
        for name, tensor in fit.explainer.state_dict().items()
    }
    checkpoint_payload = {
        "schema_version": PG_CHECKPOINT_SCHEMA_VERSION,
        "method": "target_local_pgexplainer",
        "study": str(study),
        "case_id": str(case_id),
        "config_index": int(grid_point.config_index),
        "reference_edge_count": float(grid_point.reference_edge_count),
        "source_size_coefficient": float(grid_point.source_size_coefficient),
        "config": asdict(grid_point.config),
        "training_seed": int(fit.training_seed),
        "source_commit": str(source_commit),
        "num_edges": int(num_edges),
        "raw_graph_hash": str(raw_graph_hash),
        "structure_hash": str(structure_hash),
        "edge_scores": fit.edge_scores.detach().cpu(),
        "explainer_state_dict": state_dict,
        "training_steps": [
            {
                "epoch": int(step.epoch),
                **asdict(step.metrics),
            }
            for step in fit.steps
        ],
    }
    atomic_torch_save(checkpoint_path, checkpoint_payload)
    checkpoint_sha256 = sha256_file(checkpoint_path)
    return checkpoint_path, checkpoint_sha256


def write_pg_fit_result(
    *,
    output_dir: Path | str,
    study: str,
    case_id: str,
    grid_point: PGExplainerGridPoint,
    training_seed: int,
    development_auroc: float | None,
    mean_density: float,
    raw_graph_hash: str,
    structure_hash: str,
    num_edges: int,
    optimizer_example_count: int,
    returned_example_count: int,
    elapsed_seconds: float,
    peak_cuda_memory_bytes: int | None,
    source_commit: str,
    checkpoint_path: Path | str,
    checkpoint_sha256: str,
    extra_result_fields: Mapping[str, object] | None = None,
) -> tuple[Path, dict[str, object]]:
    """Write the compact scalar result only after all required evaluation passes."""
    expected_checkpoint_path, result_path = fit_artifact_paths(
        output_dir,
        study=study,
        case_id=case_id,
        config_index=grid_point.config_index,
        seed=training_seed,
    )
    resolved_checkpoint_path = Path(checkpoint_path)
    if resolved_checkpoint_path != expected_checkpoint_path:
        raise ValueError(
            "Checkpoint path does not match the canonical fit artifact path."
        )
    if (
        not resolved_checkpoint_path.is_file()
        or sha256_file(resolved_checkpoint_path) != checkpoint_sha256
    ):
        raise ValueError("Checkpoint does not match its declared SHA-256.")

    result: dict[str, object] = {
        "schema_version": PG_RESULT_SCHEMA_VERSION,
        "status": "complete",
        "method": "target_local_pgexplainer",
        "study": str(study),
        "case_id": str(case_id),
        "config_index": int(grid_point.config_index),
        "reference_edge_count": float(grid_point.reference_edge_count),
        "source_size_coefficient": float(grid_point.source_size_coefficient),
        "density_coefficient": float(grid_point.config.density_coefficient),
        "entropy_coefficient": float(grid_point.config.entropy_coefficient),
        "training_seed": int(training_seed),
        "source_commit": str(source_commit),
        "num_edges": int(num_edges),
        "optimizer_example_count": int(optimizer_example_count),
        "returned_example_count": int(returned_example_count),
        "development_auroc": (
            None if development_auroc is None else float(development_auroc)
        ),
        "mean_density": float(mean_density),
        "raw_graph_hash": str(raw_graph_hash),
        "structure_hash": str(structure_hash),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha256,
        "elapsed_seconds": float(elapsed_seconds),
        "peak_cuda_memory_bytes": (
            None
            if peak_cuda_memory_bytes is None
            else int(peak_cuda_memory_bytes)
        ),
    }
    if extra_result_fields:
        overlap = sorted(set(result).intersection(extra_result_fields))
        if overlap:
            raise ValueError(
                f"extra_result_fields cannot replace canonical fields: {overlap}."
            )
        result.update(dict(extra_result_fields))
    atomic_write_json(
        result_path,
        result,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )
    return result_path, result


def write_pg_fit_artifacts(
    *,
    output_dir: Path | str,
    study: str,
    case_id: str,
    grid_point: PGExplainerGridPoint,
    fit: TargetLocalPGFit,
    development_auroc: float | None,
    mean_density: float,
    raw_graph_hash: str,
    structure_hash: str,
    num_edges: int,
    optimizer_example_count: int,
    returned_example_count: int,
    elapsed_seconds: float,
    peak_cuda_memory_bytes: int | None,
    source_commit: str,
    extra_result_fields: Mapping[str, object] | None = None,
) -> tuple[Path, Path, dict[str, object]]:
    """Write one scorer checkpoint and its compact scalar result record."""
    checkpoint_path, checkpoint_sha256 = write_pg_checkpoint(
        output_dir=output_dir,
        study=study,
        case_id=case_id,
        grid_point=grid_point,
        fit=fit,
        raw_graph_hash=raw_graph_hash,
        structure_hash=structure_hash,
        num_edges=num_edges,
        source_commit=source_commit,
    )
    result_path, result = write_pg_fit_result(
        output_dir=output_dir,
        study=study,
        case_id=case_id,
        grid_point=grid_point,
        training_seed=fit.training_seed,
        development_auroc=development_auroc,
        mean_density=mean_density,
        raw_graph_hash=raw_graph_hash,
        structure_hash=structure_hash,
        num_edges=num_edges,
        optimizer_example_count=optimizer_example_count,
        returned_example_count=returned_example_count,
        elapsed_seconds=elapsed_seconds,
        peak_cuda_memory_bytes=peak_cuda_memory_bytes,
        source_commit=source_commit,
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=checkpoint_sha256,
        extra_result_fields=extra_result_fields,
    )
    return checkpoint_path, result_path, result


def load_pg_fit_result(path: Path | str) -> dict[str, object]:
    """Load and minimally validate one completed scalar fit record."""
    import json

    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not load PG fit result {source}.") from exc
    if not isinstance(payload, dict):
        raise ValueError("PG fit result must contain one JSON object.")
    if (
        payload.get("schema_version") != PG_RESULT_SCHEMA_VERSION
        or payload.get("status") != "complete"
        or payload.get("method") != "target_local_pgexplainer"
    ):
        raise ValueError(f"PG fit result {source} has the wrong identity.")
    checkpoint_path = Path(str(payload.get("checkpoint_path", "")))
    expected_hash = str(payload.get("checkpoint_sha256", ""))
    if not checkpoint_path.is_file() or sha256_file(checkpoint_path) != expected_hash:
        raise ValueError(f"PG fit result {source} has an invalid checkpoint binding.")
    return payload


__all__ = [
    "PG_CHECKPOINT_SCHEMA_VERSION",
    "PG_RESULT_SCHEMA_VERSION",
    "fit_artifact_paths",
    "load_pg_fit_result",
    "write_pg_checkpoint",
    "write_pg_fit_artifacts",
    "write_pg_fit_result",
]
