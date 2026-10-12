"""Result records and checkpoints for PGExplainer fits."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

from mi.data.feature_bank import atomic_torch_save
from mi.file_io import atomic_write_json
from mi.importance.pg_explainer.config import (
    PGExplainerGridPoint,
    serialize_pgexplainer_grid_point,
)
from mi.importance.pg_explainer.training import TargetLocalPGFit

PG_CHECKPOINT_SCHEMA_VERSION = 4
PG_RESULT_SCHEMA_VERSION = 4
PG_METHOD = "target_local_pgexplainer"


def fit_artifact_paths(
    output_dir: Path | str,
    *,
    study: str,
    case_id: str,
    config_index: int,
    seed: int,
) -> tuple[Path, Path]:
    """Return the checkpoint and result paths for a fit."""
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
    num_edges: int,
) -> Path:
    """Write the checkpoint of one trained PGExplainer and return its path."""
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
        "method": PG_METHOD,
        "study": str(study),
        "case_id": str(case_id),
        "config_index": int(grid_point.config_index),
        "grid_point": serialize_pgexplainer_grid_point(grid_point),
        "reference_edge_count": float(grid_point.reference_edge_count),
        "source_size_coefficient": float(grid_point.source_size_coefficient),
        "config": asdict(grid_point.config),
        "training_seed": int(fit.training_seed),
        "num_edges": int(num_edges),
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
    return checkpoint_path


def write_pg_fit_result(
    *,
    output_dir: Path | str,
    study: str,
    case_id: str,
    grid_point: PGExplainerGridPoint,
    training_seed: int,
    evaluation_metrics: Mapping[str, object],
    mean_density: float,
    num_edges: int,
    optimizer_example_count: int,
    returned_example_count: int,
    elapsed_seconds: float,
    peak_cuda_memory_bytes: int | None,
    checkpoint_path: Path | str,
    extra_result_fields: Mapping[str, object] | None = None,
) -> tuple[Path, dict[str, object]]:
    """Write the result record of one completed fit and return its path and contents."""
    expected_checkpoint_path, result_path = fit_artifact_paths(
        output_dir,
        study=study,
        case_id=case_id,
        config_index=grid_point.config_index,
        seed=training_seed,
    )
    resolved_checkpoint_path = Path(checkpoint_path)
    if resolved_checkpoint_path != expected_checkpoint_path:
        raise ValueError("Checkpoint path does not match the expected checkpoint path.")
    if not resolved_checkpoint_path.is_file():
        raise ValueError(
            f"PGExplainer checkpoint is missing: {resolved_checkpoint_path}."
        )

    result: dict[str, object] = {
        "schema_version": PG_RESULT_SCHEMA_VERSION,
        "status": "complete",
        "method": PG_METHOD,
        "study": str(study),
        "case_id": str(case_id),
        "config_index": int(grid_point.config_index),
        "grid_point": serialize_pgexplainer_grid_point(grid_point),
        "reference_edge_count": float(grid_point.reference_edge_count),
        "source_size_coefficient": float(grid_point.source_size_coefficient),
        "density_coefficient": float(grid_point.config.density_coefficient),
        "entropy_coefficient": float(grid_point.config.entropy_coefficient),
        "training_seed": int(training_seed),
        "num_edges": int(num_edges),
        "optimizer_example_count": int(optimizer_example_count),
        "returned_example_count": int(returned_example_count),
        "evaluation_metrics": {
            str(name): float(value) for name, value in evaluation_metrics.items()
        },
        "mean_density": float(mean_density),
        "checkpoint_filename": resolved_checkpoint_path.name,
        "elapsed_seconds": float(elapsed_seconds),
        "peak_cuda_memory_bytes": (
            None if peak_cuda_memory_bytes is None else int(peak_cuda_memory_bytes)
        ),
    }
    if extra_result_fields:
        overlap = sorted(set(result).intersection(extra_result_fields))
        if overlap:
            raise ValueError(
                f"extra_result_fields cannot replace standard result fields: {overlap}."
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


def load_pg_fit_result(path: Path | str) -> dict[str, object]:
    """Load one completed fit result and check its structure."""
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not load PGExplainer fit result {source}.") from exc
    if not isinstance(payload, dict):
        raise ValueError("PGExplainer fit result must contain one JSON object.")
    if (
        payload.get("schema_version") != PG_RESULT_SCHEMA_VERSION
        or payload.get("status") != "complete"
        or payload.get("method") != PG_METHOD
    ):
        raise ValueError(
            f"PGExplainer fit result {source} has the wrong schema version, status, or method."
        )
    for field in ("study", "case_id", "checkpoint_filename"):
        value = payload.get(field)
        if not isinstance(value, str) or not value:
            raise ValueError(f"PGExplainer fit result {source} lacks a valid {field}.")
    for field in ("config_index", "training_seed", "num_edges"):
        value = payload.get(field)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(
                f"PGExplainer fit result {source} lacks an integer {field}."
            )
    checkpoint_filename = str(payload["checkpoint_filename"])
    if Path(checkpoint_filename).name != checkpoint_filename:
        raise ValueError(
            f"PGExplainer fit result {source} has a checkpoint name that includes a directory."
        )
    metrics = payload.get("evaluation_metrics")
    if not isinstance(metrics, Mapping):
        raise ValueError(f"PGExplainer fit result {source} has no evaluation metrics.")
    mean_density = payload.get("mean_density")
    if isinstance(mean_density, bool) or not isinstance(mean_density, (int, float)):
        raise ValueError(
            f"PGExplainer fit result {source} lacks a numeric mean density."
        )
    return payload
