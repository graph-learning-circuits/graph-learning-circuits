from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from mi.evaluation.official_interpbench_evaluation import (
    OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC,
)
from mi.importance.pg_explainer.adapter import CircuitLossMetrics
from mi.importance.pg_explainer.artifacts import (
    fit_artifact_paths,
    load_pg_fit_result,
    write_pg_checkpoint,
    write_pg_fit_result,
)
from mi.importance.pg_explainer.config import build_pgexplainer_grid
from mi.importance.pg_explainer.training import PGTrainingStep


def _fit() -> SimpleNamespace:
    return SimpleNamespace(
        explainer=torch.nn.Linear(2, 1),
        training_seed=0,
        edge_scores=torch.tensor([0.8, 0.2]),
        steps=(
            PGTrainingStep(
                epoch=0,
                metrics=CircuitLossMetrics(
                    loss=1.0,
                    faithfulness=0.5,
                    density_penalty=0.3,
                    entropy_penalty=0.2,
                    mean_density=0.5,
                ),
            ),
        ),
    )


def _metrics() -> dict[str, float]:
    return {
        OFFICIAL_INTERPBENCH_PROMOTED_EDGE_AUROC: 0.75,
    }


def test_fit_artifacts_write_a_checkpoint_and_a_plain_scalar_result(tmp_path):
    point = build_pgexplainer_grid(10.0)[0]
    checkpoint_path = write_pg_checkpoint(
        output_dir=tmp_path,
        study="hpo",
        case_id="3",
        grid_point=point,
        fit=_fit(),
        num_edges=2,
    )
    result_path, result = write_pg_fit_result(
        output_dir=tmp_path,
        study="hpo",
        case_id="3",
        grid_point=point,
        training_seed=0,
        evaluation_metrics=_metrics(),
        mean_density=0.5,
        num_edges=2,
        optimizer_example_count=1_000,
        returned_example_count=1_200,
        elapsed_seconds=2.0,
        peak_cuda_memory_bytes=1024,
        checkpoint_path=checkpoint_path,
    )

    expected_checkpoint, expected_result = fit_artifact_paths(
        tmp_path,
        study="hpo",
        case_id="3",
        config_index=point.config_index,
        seed=0,
    )
    assert checkpoint_path == expected_checkpoint
    assert result_path == expected_result
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert torch.equal(checkpoint["edge_scores"], torch.tensor([0.8, 0.2]))
    assert result["checkpoint_filename"] == checkpoint_path.name
    assert load_pg_fit_result(result_path) == result


def test_result_rejects_a_checkpoint_written_elsewhere(tmp_path):
    point = build_pgexplainer_grid(10.0)[0]
    checkpoint_path = write_pg_checkpoint(
        output_dir=tmp_path,
        study="hpo",
        case_id="3",
        grid_point=point,
        fit=_fit(),
        num_edges=2,
    )
    with pytest.raises(ValueError, match="expected checkpoint path"):
        write_pg_fit_result(
            output_dir=tmp_path,
            study="hpo",
            case_id="4",
            grid_point=point,
            training_seed=0,
            evaluation_metrics=_metrics(),
            mean_density=0.5,
            num_edges=2,
            optimizer_example_count=1_000,
            returned_example_count=1_200,
            elapsed_seconds=2.0,
            peak_cuda_memory_bytes=1024,
            checkpoint_path=checkpoint_path,
        )
