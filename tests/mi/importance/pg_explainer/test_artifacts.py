from __future__ import annotations

from types import SimpleNamespace

import torch

from mi.importance.pg_explainer.adapter import CircuitLossMetrics
from mi.importance.pg_explainer.artifacts import (
    load_pg_fit_result,
    write_pg_fit_artifacts,
)
from mi.importance.pg_explainer.config import build_pgexplainer_grid
from mi.importance.pg_explainer.training import PGTrainingStep


def test_fit_artifacts_bind_complete_checkpoint_and_scalar_result(tmp_path):
    explainer = torch.nn.Linear(2, 1)
    fit = SimpleNamespace(
        explainer=explainer,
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
    point = build_pgexplainer_grid(10.0)[0]
    checkpoint_path, result_path, result = write_pg_fit_artifacts(
        output_dir=tmp_path,
        study="hpo",
        case_id="3",
        grid_point=point,
        fit=fit,
        development_auroc=0.75,
        mean_density=0.5,
        raw_graph_hash="a" * 64,
        structure_hash="b" * 64,
        num_edges=2,
        optimizer_example_count=1_000,
        returned_example_count=1_200,
        elapsed_seconds=2.0,
        peak_cuda_memory_bytes=1024,
        source_commit="c" * 40,
    )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert torch.equal(checkpoint["edge_scores"], torch.tensor([0.8, 0.2]))
    assert result["checkpoint_path"] == str(checkpoint_path)
    assert load_pg_fit_result(result_path) == result
